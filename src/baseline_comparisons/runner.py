"""Matched V2 runner. Native physics/evaluation, isolated adaptive policies."""
from copy import deepcopy
from contextlib import ExitStack
from dataclasses import asdict
from functools import wraps
from unittest.mock import patch
from collections import Counter
import json
from pathlib import Path
import random
import time
import uuid
import numpy as np
import torch
from .adapters import (ReLoBRaLo, QuadraticAttention, HistoricalAttention,
                       inverse_gradient_weights, residual_gradient_penalty)
from .pars import PaRS
from src.losses.modern_baselines import ReLoBRaLoWeights, ResidualAttentionState
from .ropinn import RoPINN
from .rad import select_candidates
from .compute_accounting import ComputeAccounting
from .protocol import manifest, observations, evaluation_coordinates, source_hashes
from .registry import METHODS, AC_ABLATIONS, KOVASZNAY_ABLATIONS, ADAPTIVE, OPERATORS, validate
from src.sampling.residual_sampler import sample_from_score_grid
from src.training.kovasznay_v2_publication import (
    KovasznayV2PublicationTrainer, digest, clean, file_sha)
from .storage import atomic_json, replace
from src.pde_generalization.trainer import PDEGeneralizationTrainer
from src.pde_generalization.losses import compute_training_loss
from src.pde_generalization.residuals import compute_residuals
from src.physics.navier_stokes import navier_stokes_residuals


class ComparisonRun:
    def __init__(self, cfg, method, output, policy=None, smoke=False,
                 budget_seconds=None, resume=False, *, step_cap=None, pilot=False,
                 progress=None, work_reference=None):
        self.attempt_started=time.perf_counter()
        self.attempt_id=uuid.uuid4().hex
        self.cfg, self.method, self.path = deepcopy(cfg), method, Path(output)
        self.benchmark = cfg['benchmark']
        validate(self.benchmark, method)
        if budget_seconds is not None and budget_seconds <= 0: raise ValueError('Budget must be positive')
        if self.path.exists() and any(self.path.iterdir()) and not resume:
            raise FileExistsError(f'Refusing to overwrite {self.path}')
        if resume and not (self.path/'comparison_checkpoint.pt').exists():
            raise FileNotFoundError('No complete comparison checkpoint')
        self.path.mkdir(parents=True,exist_ok=True)
        self.policy = deepcopy(policy or {})
        self.smoke, self.budget_seconds = smoke, budget_seconds
        self.pilot, self.step_cap = pilot, step_cap
        self.progress, self.work_reference = progress, work_reference
        self.preprocess_seconds = 0.
        self._last_progress = 0.
        self.batch_origin_step = 0
        self.numerical = None
        self.operator_rows, self.policy_rows = [], []
        self.inverse_weights = None
        self.pilot_scales = None
        self.residual_attention = None
        self.pars = PaRS(**self.policy.get("pars_openreview", {})) if method == "pars_openreview" else None
        if method == "vanilla_extra_work":
            if (work_reference is None or step_cap != work_reference["model_optimizer_calls"] or
                    step_cap < cfg["controller_v2"]["total_steps"]):
                raise ValueError("Extra-work Vanilla requires the seed-matched audited full V2 count")
        # Native backend writes only in its own namespace, never scientific archives.
        mode = 'vara_v2' if method in ADAPTIVE else 'vanilla'
        if self.benchmark == 'kovasznay':
            self.backend = KovasznayV2PublicationTrainer(cfg,mode,self.path/'native',
                resume=resume,ablation=KOVASZNAY_ABLATIONS.get(method))
            if method in OPERATORS:
                self.backend.comparison_operator = self.numerical_residuals
            if progress is not None and method in ADAPTIVE:
                self.backend.comparison_progress = self.emit_progress
        else:
            if method == "ac_legacy_no_guard":
                mode = "vara_v2_no_guard"
            effective = deepcopy(cfg)
            overrides = dict(AC_ABLATIONS.get(method, {}))
            if smoke and "probe_steps" in overrides:
                overrides["probe_steps"] = {"ac_probe_10": 1, "ac_probe_50": 2}[method]
            effective["controller_v2"].update(overrides)
            self.backend = PDEGeneralizationTrainer(effective,mode,self.path/'native')
            if method in ADAPTIVE:
                self.backend.comparison_progress = self.emit_progress
        self.model, self.optimizer = self.backend.model, self.backend.optimizer
        self.device = self.backend.device
        self.fair = manifest(self.backend,self.benchmark,cfg)
        self.identity = digest(dict(config=cfg,method=method,policy=self.policy,smoke=smoke,
                                    budget_seconds=budget_seconds,step_cap=step_cap,pilot=pilot,
                                    work_reference=work_reference))
        self.compute = ComputeAccounting(self.model,self.optimizer,self.device)
        self.rng = np.random.default_rng(cfg['seed']+70003)
        self.step, self.next_block = 0, -1
        self.batch, self.attention = None, None
        self.logs = []
        self.ropinn = RoPINN(cfg['seed']+50003, **self.policy.get('ropinn',{}))
        self.relo = None
        if not resume:
            atomic_json(self.path/'manifest.json',self.fair)
            effective_controller = dict(self.backend.config["controller_v2"])
            if self.benchmark != "kovasznay" and self.backend.controller is not None:
                effective_controller.update(asdict(self.backend.controller.config))
                effective_controller["rollback_enabled"] = self.backend.rollback_enabled
            atomic_json(self.path/'resolved_config.json',dict(benchmark=cfg,method=method,policy=self.policy,
                effective_controller=effective_controller, step_cap=step_cap, pilot=pilot,
                native_mode=mode, ablation=KOVASZNAY_ABLATIONS.get(method), work_reference=work_reference))
            torch.save(observations(self.backend,self.benchmark),self.path/'permitted_observations.pt')
        else: self.restore()

    @property
    def interior_key(self): return 'xy_f' if self.benchmark == 'kovasznay' else 'interior'

    @property
    def total_steps(self): return self.step_cap or self.cfg['controller_v2']['total_steps']

    def validation_terms(self):
        batch = self.backend.diag_batch if self.benchmark == "kovasznay" else self.backend.diagnostic_batch
        numeric = getattr(self.backend, "comparison_operator", None)
        if numeric:
            self.backend.comparison_operator = None
        try:
            values, _ = self.pointwise(batch)
            return {name: float(value.detach().mean()) for name, value in values.items()}
        finally:
            if numeric:
                self.backend.comparison_operator = numeric

    def emit_progress(self, retained, phase, force=False):
        if self.progress is None:
            return
        now = time.perf_counter()
        if not force and now - self._last_progress < 1.:
            return
        self._last_progress = now
        elapsed = now - self.attempt_started
        self.progress(dict(step=retained, total_steps=self.total_steps, phase=phase, seed=self.cfg["seed"],
            mode=self.method, optimizer_calls=self.compute.counts["model_optimizer_calls"],
            elapsed_seconds=elapsed,
            eta_seconds=elapsed * (self.total_steps - retained) / retained if retained else None))

    def numerical_residuals(self, model, points, nu):
        if self.numerical is None:
            self.assemble_stencil(points)
        self.compute.counts["residual_calls"] += 1
        self.compute.counts["residual_points"] += len(points)
        self.compute.counts["stencil_neighbor_contributions"] += self.numerical.coefficients.shape[-1] * len(points)
        if self.method == "fd":
            self.compute.counts["extra_neighbor_forward_points"] += self.numerical.support.numel() // 2
        return self.numerical.residuals(model, points, nu)

    def assemble_stencil(self, points):
        from .numerical_operators import finite_difference, least_squares_difference
        self.compute.sync()
        started = time.perf_counter()
        settings = self.policy.get(self.method, {})
        if self.method == "fd":
            self.numerical = finite_difference(points, self.backend.benchmark.bounds, settings.get("spacing", .025))
        else:
            count = min(settings.get("neighbors", 18), len(points) - 1)
            self.numerical = least_squares_difference(points, count, settings.get("condition_limit", 1e5))
        self.compute.sync()
        seconds = time.perf_counter() - started
        self.preprocess_seconds += seconds
        self.operator_rows.append(dict(step=self.step, condition_max=self.numerical.condition_max,
            closures=self.numerical.closure_centers, seconds=seconds,
            neighbors=self.numerical.coefficients.shape[-1], centers=len(points)))


    def draw_batch(self):
        if self.benchmark == 'kovasznay': return self.backend.initial_batch()
        return self.backend._training_batch(adaptive=False)

    def residual(self, points):
        if self.benchmark == 'kovasznay':
            r = navier_stokes_residuals(self.model, points, self.backend.benchmark.nu, steady=True,
                                       detach_coords=False)
            return [r[n] for n in ('f_u','f_v','f_c')]
        r = compute_residuals(self.model,points,self.backend.benchmark)
        return [r['f_ac'] if 'f_ac' in r else r['f_advdiff']]

    def pointwise(self, batch):
        if self.benchmark == 'kovasznay':
            values = self.backend.pointwise(batch)
            values.pop('pde')  # Avoid double counting the aggregate NS residual.
            return values, self.backend.pressure_gauge_loss()
        result = compute_training_loss(self.model,self.backend.benchmark,batch,
                                       self.backend.weights,self.backend.patch_grid)
        channel = {'pde':'pde_residual','bc':'boundary_mismatch',
                   'ic':'initial_condition_mismatch','sparse_data':'sparse_data_mismatch'}
        return {n:result.channels[key][0] for n,key in channel.items() if key in result.channels}, result.total.new_zeros(())

    def resample(self):
        batch = self.draw_batch()
        if self.pars:
            with self.compute.phase("policy_pareto_search"):
                update = self.pars.refresh(self, batch)
            if update:
                self.policy_rows.append(dict(step=self.step, **update))
        self.batch = batch
        self.batch_origin_step = self.step
        self.numerical = None
        if self.method == "gradient_balanced":
            self.inverse_weights = self.cfg["training"]["weights"].copy()
        if self.method == "residual_attention" and self.residual_attention is None:
            self.residual_attention = ResidualAttentionState(len(batch[self.interior_key]),
                **self.policy.get("residual_attention", {}))
        if self.method == "self_adaptive_legacy":
            self.attention = HistoricalAttention({name: batch[key].new_zeros(len(batch[key]))
                                                 for name, key in (("pde", "interior"), ("bc", "boundary"))},
                                                 **self.policy.get("self_adaptive_legacy", {}))
        if self.method in {'rad','rar_fixed','rar'} and self.step:
            cfg = self.policy.get('rad',{})
            count = len(self.batch[self.interior_key])
            pool_size = max(count,int(cfg.get('candidate_pool',10000)))
            if self.benchmark == 'kovasznay':
                pool = self.backend._coordinates(self.rng,pool_size).to(self.device)
            else: pool = self.backend._sample_uniform(pool_size,self.rng)
            scores=[]
            for part in pool.split(int(cfg.get('chunk_size',1024))):
                coords=part.detach().clone().requires_grad_(True)
                scores.append(sum(r.detach().square() for r in self.residual(coords)).sqrt().reshape(-1).cpu())
            self.compute.counts['candidate_pool_points'] += pool_size
            residual=torch.cat(scores).numpy()
            if self.method=='rar':
                # Exactly the existing residual_sampler kernel and .5 mixture;
                # fixed BC/data identities are retained for the matched V2 contract.
                n=count//2
                selected=sample_from_score_grid(pool.detach().cpu().numpy(),residual,n,self.rng)
                uniform=self.batch[self.interior_key][:count-n]
                self.batch[self.interior_key]=torch.cat([uniform,torch.as_tensor(selected,
                    device=uniform.device,dtype=uniform.dtype)])
            else:
                indices = select_candidates(residual,count,self.rng,self.method,
                                            cfg.get('k',1.),cfg.get('c',1.))
                self.batch[self.interior_key] = pool[indices]
        if self.method == 'self_adaptive':
            values,_ = self.pointwise(self.batch)
            old = self.attention
            self.attention = QuadraticAttention(values,self.cfg['seed']+60003+self.step,
                self.policy.get('self_adaptive',{}).get('lr',.005),
                self.policy.get('self_adaptive',{}).get('initial_scale',100.))
            if old is not None:
                # Preserve observation masks AND Adam moments, reset only resampled PDE points.
                interior = {'momentum_u','momentum_v','continuity','pde'}
                for n,p in self.attention.masks.items():
                    if n not in interior:
                        with torch.no_grad(): p.copy_(old.masks[n])
                        if old.masks[n] in old.optimizer.state:
                            self.attention.optimizer.state[p] = deepcopy(old.optimizer.state[old.masks[n]])

    def train_step(self):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        batch = dict(self.batch)
        radius = self.ropinn.radius
        if self.method == 'ropinn': batch[self.interior_key] = self.ropinn.sample(batch[self.interior_key])
        if self.method in {"vanilla", "vanilla_extra_work", *OPERATORS}:
            if self.benchmark == 'kovasznay': total,terms,gauge = self.backend.loss(batch)
            else:
                result = compute_training_loss(self.model,self.backend.benchmark,batch,self.backend.weights,self.backend.patch_grid)
                total,terms,gauge = result.total,result.components,result.total.new_zeros(())
        else:
            pointwise,gauge = self.pointwise(batch)
            terms = {n:v.mean() for n,v in pointwise.items()}
            if self.attention is not None:
                self.attention.optimizer.zero_grad(set_to_none=True)
                terms = self.attention.reduce(pointwise)
            weights = self.cfg['training']['weights'].copy()
            if self.residual_attention is not None:
                attention = self.residual_attention.update((pointwise["pde"] + 1e-18).sqrt())
                terms["pde"] = (attention * pointwise["pde"]).mean()
            if self.method == "gradient_balanced":
                settings = dict(self.policy.get("gradient_balanced", {}))
                every = settings.pop("update_every", 10)
                if (self.step - self.batch_origin_step) % every == 0:
                    with self.compute.phase("policy_gradient_balancing"):
                        self.inverse_weights = inverse_gradient_weights(
                            terms, list(self.model.parameters()), weights, self.inverse_weights, **settings)
                weights = self.inverse_weights
            if self.method in {"relobralo", "relobralo_legacy"}:
                names = [n for n in terms if weights.get(n,0)>0]
                if self.relo is None:
                    cls = ReLoBRaLo if self.method == "relobralo" else ReLoBRaLoWeights
                    self.relo = cls(names, seed=self.cfg['seed'] + 80003, **self.policy.get(self.method, {}))
                adaptive = self.relo.update(terms)
                weights = ({n:w*adaptive.get(n,1) for n,w in weights.items()} if self.method == "relobralo"
                           else adaptive)
            total = (self.pars.objective(pointwise) if self.pars else
                     sum(weights.get(n,0)*v for n,v in terms.items())) + gauge
            if self.method == 'gpinn':
                coords=batch[self.interior_key].detach().clone().requires_grad_(True)
                penalty = residual_gradient_penalty(self.residual(coords),coords)
                total = total + self.policy.get('gpinn',{}).get('weight',.01)*penalty
        if not torch.isfinite(total): raise FloatingPointError('Nonfinite loss')
        total.backward()
        if self.method == 'ropinn':
            # Capture unmodified gradients before common benchmark clipping.
            g=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                         for p in self.model.parameters()])
            self.ropinn.calibrate([g])
        maximum = self.cfg.get('optimizer',{}).get('max_grad_norm',self.cfg['training'].get('gradient_clip',10))
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),maximum)
        if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
        self.optimizer.step()
        if self.attention is not None:
            self.attention.optimizer.step()
            if isinstance(self.attention, HistoricalAttention):
                self.attention.clamp()
            self.compute.counts['auxiliary_optimizer_calls'] += 1
        self.step += 1
        self.emit_progress(self.step, "training")
        self.logs.append(dict(step=self.step,loss=float(total.detach()),
            components={n:float(v.detach()) for n,v in terms.items()},
            ropinn_radius=radius if self.method=='ropinn' else None,
            ropinn_gradient_variance=self.ropinn.gradient_variance if self.method=='ropinn' else None,
            relobralo_weights=self.relo.as_dict() if self.relo else None,
            gradient_balanced_weights=self.inverse_weights))

    def train_baseline(self):
        c=self.cfg['controller_v2']
        boundaries={0,c['warmup_steps']} | {c['warmup_steps']+i*c['block_steps'] for i in range(c['control_blocks'])}
        if self.method == "vanilla_extra_work":
            boundaries.update(range(c["total_steps"], self.total_steps, c["block_steps"]))
        while self.step < self.total_steps:
            if self.compute.exhausted(self.budget_seconds): break
            if self.batch is None or self.step in boundaries:
                with self.compute.phase("sampling"):
                    self.resample()
            self.train_step()
            if self.step % int(self.policy.get('checkpoint_every',100)) == 0:
                self.checkpoint(active=True)

    def train_vara(self):
        t,c=self.backend,self.backend.config['controller_v2']
        if self.benchmark == 'kovasznay':
            # Existing native atomic block checkpoints and exact rollback are reused.
            for block in range(t.next_block,c['control_blocks']):
                if block < 0: continue
                if self.step >= self.total_steps: break
                if self.compute.exhausted(self.budget_seconds) and t.global_step: break
                t.train_protocol(stop_after_block=block)
                self.step=t.global_step
                self.checkpoint(active=True)
            return
        if self.next_block == -1:
            t._commit_rows(t._train_steps(t._training_batch(adaptive=False),c['warmup_steps'],phase='warmup'))
            t._log_allocation(-1)
            self.step=t.applied_optimizer_steps
            self.next_block=0
            self.checkpoint(active=True)
        # Native PDE orchestration, unchanged decisions; checkpoint at retained block boundaries.
        for block in range(self.next_block,c['control_blocks']):
            if self.step >= self.total_steps: break
            if self.compute.exhausted(self.budget_seconds): break
            before=t._diagnose();metrics=t._controller_metrics(before)
            t.controller.update_history(before.names,before.normalized_scores,metrics)
            weak=t.detector.detect(before.normalized_scores,before.names,t.patch_grid)
            candidates=t.controller.candidates(weak)
            t._route_candidate_losses(candidates)
            candidates=t._filter_ablation_candidates(candidates)
            ranked=t.controller.rank(candidates,t._candidate_influence(candidates))
            active=[]
            for candidate in ranked:
                if candidate.prefiltered:
                    t.prefiltered_interventions+=1
                    t._record_decision(block,candidate,t.controller.record_prefilter(candidate,update_trust=False))
                else: active.append(candidate)
            if not active:
                t._commit_rows(t._train_steps(t._training_batch(adaptive=True),c['block_steps'],phase=f'block_{block}_no_action'))
            elif t.controller.config.counterfactual_probe_enabled:
                t._counterfactual_block(block,active[0],before,metrics,c)
            else: t._unguarded_block(block,active[0],before,metrics,c)
            t._log_allocation(block)
            self.next_block=block+1;self.step=t.applied_optimizer_steps
            self.checkpoint(active=True)

    def checkpoint(self, active=False):
        t=self.backend
        if self.benchmark=='kovasznay': native=t._snapshot()
        else:
            native=dict(model=deepcopy(self.model.state_dict()),optimizer=deepcopy(self.optimizer.state_dict()),
                sampling=deepcopy(t.sampling_rng.bit_generator.state),
                controller=deepcopy(t.controller.__dict__) if t.controller else None,
                detector=deepcopy(t.detector.__dict__),
                bookkeeping={n:deepcopy(getattr(t,n)) for n in ('loss_rows','decision_rows','allocation_history',
                    'applied_optimizer_steps','optimizer_step_calls','objective_evaluation_count',
                    'diagnostic_evaluation_count','accepted_interventions','rejected_interventions',
                    'prefiltered_interventions','rollback_count')})
        seconds=self.compute.seconds
        if active:
            self.compute.sync();seconds += time.perf_counter()-self.compute.started
        payload=dict(identity=self.identity,source=source_hashes(),fair=self.fair,step=self.step,
            next_block=self.next_block,native=native,batch=self.batch,logs=self.logs,
            pilot_scales=self.pilot_scales,
            ropinn=self.ropinn.state_dict(),relo=(self.relo.state_dict() if isinstance(self.relo, ReLoBRaLo) else
                ({**self.relo.__dict__, "generator": self.relo.generator.get_state()} if self.relo else None)),
            pars=self.pars.state_dict() if self.pars else None,
            residual_attention=self.residual_attention.values if self.residual_attention else None,
            inverse_weights=self.inverse_weights,batch_origin_step=self.batch_origin_step,
            numerical=self.numerical,preprocess_seconds=self.preprocess_seconds,
            operator_rows=self.operator_rows,policy_rows=self.policy_rows,
            attention=self.attention.state_dict() if self.attention else None,
            compute={**self.compute.state_dict(), "seconds": seconds},rng=self.rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if self.device.type=='cuda' else [],
            numpy_rng=np.random.get_state(),python_rng=random.getstate())
        tmp=self.path/'comparison_checkpoint.pt.tmp'
        with self.compute.phase("checkpoint_io"):
            torch.save(payload,tmp);replace(tmp,self.path/'comparison_checkpoint.pt')
            atomic_json(self.path/'checkpoint_integrity.json',dict(sha256=file_sha(self.path/'comparison_checkpoint.pt')))

    def restore(self):
        status=self.path/'status.json'
        if status.exists() and json.loads(status.read_text()).get('status')=='RUNNING':
            raise RuntimeError('Unclean process termination: exact physical work after checkpoint is unknown; preserve run and start a new attempt directory')
        path=self.path/'comparison_checkpoint.pt'
        if file_sha(path)!=json.loads((self.path/'checkpoint_integrity.json').read_text())['sha256']:
            raise ValueError('Checkpoint integrity failure')
        # Only load locally produced checkpoints; pickle contains controller/Python RNG state.
        p=torch.load(path,map_location=self.device,weights_only=False)
        if p['identity']!=self.identity or p['source']!=source_hashes():
            raise ValueError('Configuration or source changed; resume refused')
        if p['fair']['runtime']!=self.fair['runtime']: raise ValueError('Runtime changed; resume refused')
        self.fair=p['fair'];self.step=p['step'];self.next_block=p['next_block'];self.batch=p['batch'];self.logs=p['logs']
        t=self.backend;s=p['native']
        if self.benchmark=='kovasznay': t._restore(s)
        else:
            self.model.load_state_dict(s['model']);self.optimizer.load_state_dict(deepcopy(s['optimizer']))
            t.sampling_rng.bit_generator.state=s['sampling']
            if s['controller']: t.controller.__dict__.update(s['controller'])
            t.detector.__dict__.update(s['detector'])
            for n,v in s['bookkeeping'].items():setattr(t,n,v)
        self.ropinn.load_state_dict(p['ropinn'])
        if p['relo']:
            state = p['relo']
            if self.method == "relobralo_legacy":
                self.relo = ReLoBRaLoWeights(state["names"])
                for key, value in state.items():
                    if key == "generator":
                        self.relo.generator.set_state(value.cpu())
                    else:
                        setattr(self.relo, key, value.cpu() if isinstance(value, torch.Tensor) else value)
            else:
                self.relo=ReLoBRaLo(state['names'],seed=0,**self.policy.get('relobralo',{}))
                self.relo.load_state_dict({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in state.items()})
        if p['attention']:
            masks = p['attention']['masks']
            if self.method == "self_adaptive_legacy":
                self.attention = HistoricalAttention(masks, **self.policy.get("self_adaptive_legacy", {}))
            else:
                self.attention=QuadraticAttention(masks,0,
                    self.policy.get('self_adaptive',{}).get('lr',.005),
                    self.policy.get('self_adaptive',{}).get('initial_scale',100.))
            self.attention.load_state_dict(p['attention'])
        self.pilot_scales = p["pilot_scales"]
        if self.pars:
            self.pars.load_state_dict(p["pars"])
        if p["residual_attention"] is not None:
            self.residual_attention = ResidualAttentionState(len(p["residual_attention"]),
                **self.policy.get("residual_attention", {}))
            self.residual_attention.values = p["residual_attention"].cpu()
        for key in ("inverse_weights","batch_origin_step","numerical","preprocess_seconds","operator_rows","policy_rows"):
            setattr(self, key, p[key])
        self.compute.counts.update(p['compute']['counts']);self.compute.seconds=p['compute']['seconds']
        self.compute.phase_seconds.update(p["compute"].get("phase_seconds", {}))
        self.compute.phase_counts = {n: Counter(v) for n,v in p["compute"].get("phase_counts", {}).items()}
        # Retain physical work performed after the last complete checkpoint if
        # an earlier Python-level interruption/failure recorded it. Abrupt kill
        # cannot be recovered exactly and is explicitly refused below.
        attempts=list((self.path/'attempts').glob('*.json'))
        for attempt in attempts:
            row=json.loads(attempt.read_text())
            for key,value in row['compute']['counts'].items():
                self.compute.counts[key]=max(self.compute.counts[key],value)
            self.compute.seconds=max(self.compute.seconds,row['compute']['seconds'])
            for name, seconds in row["compute"].get("phase_seconds", {}).items():
                self.compute.phase_seconds[name] = max(self.compute.phase_seconds[name], seconds)
            for name, counts in row["compute"].get("phase_counts", {}).items():
                recorded = self.compute.phase_counts.setdefault(name, Counter())
                for key, count in counts.items():
                    recorded[key] = max(recorded[key], count)
        self.rng.bit_generator.state=p['rng']
        torch.set_rng_state(p['torch_rng'].cpu())
        if p['cuda_rng']:torch.cuda.set_rng_state_all([v.cpu() for v in p['cuda_rng']])
        np.random.set_state(p['numpy_rng']);random.setstate(p['python_rng'])

    def evaluate(self):
        t=self.backend
        if self.benchmark=='kovasznay':
            # Existing final evaluator asserts 4000 steps. Sensitivity runs relax only
            # that assertion temporarily; coordinates/metrics/physics are identical.
            original=t.config['controller_v2']['total_steps'];original_step=t.global_step
            t.config['controller_v2']['total_steps']=self.step;t.global_step=self.step
            try:return t.evaluate_final()
            finally:t.config['controller_v2']['total_steps']=original;t.global_step=original_step
        return t._final_evaluation()

    def controller_instrumentation(self):
        stack = ExitStack()
        if self.method not in ADAPTIVE:
            return stack
        target = self.backend

        def profile(method, phase):
            original = getattr(target, method)
            @wraps(original)
            def audited(*args, **kwargs):
                with self.compute.phase(phase):
                    return original(*args, **kwargs)
            stack.enter_context(patch.object(target, method, audited))

        profile("_diagnose", "native_diagnostics")
        kovasznay = self.benchmark == "kovasznay"
        profile("_influence" if kovasznay else "_candidate_influence", "controller_influence")
        profile("initial_batch" if kovasznay else "_training_batch", "sampling")
        if kovasznay:
            profile("_checkpoint", "native_checkpoint_io")
            profile("_event", "native_journal_io")
        return stack

    def run(self):
        atomic_json(self.path/'status.json',dict(status='RUNNING',method=self.method,seed=self.cfg['seed']))
        try:
            if self.pilot and self.method == "vanilla" and self.pilot_scales is None:
                self.pilot_scales = self.validation_terms()
            initialization_seconds = time.perf_counter() - self.attempt_started
            self.emit_progress(self.step, "initialization", force=True)
            with self.compute, self.controller_instrumentation():
                if self.method in ADAPTIVE:
                    self.train_vara()
                else:
                    self.train_baseline()
            self.checkpoint()
            self.emit_progress(self.step, "evaluation", force=True)
            evaluated = time.perf_counter()
            evaluation = ComputeAccounting(self.model, self.optimizer, self.device)
            with evaluation:
                metrics = self.validation_terms() if self.pilot else self.evaluate()
            evaluation_seconds = time.perf_counter() - evaluated
            retained = self.step
            discarded = self.compute.counts["model_optimizer_calls"] - retained
            summary=dict(method=self.method,benchmark=self.benchmark,seed=self.cfg['seed'],smoke=self.smoke,
                budget_regime='compute_matched' if self.budget_seconds is not None else 'equal_steps',
                budget_seconds=self.budget_seconds,committed_steps=self.step,
                compute=self.compute.state_dict(),metrics=metrics,provenance=METHODS[self.method],
                evaluation_seconds=evaluation_seconds,evaluation_compute=evaluation.state_dict(),
                evaluation_scope="fixed training diagnostic pools" if self.pilot else "frozen held-out evaluator",
                initialization_seconds=initialization_seconds,preprocessing_seconds=self.preprocess_seconds,
                pilot_scales=self.pilot_scales,
                discarded_model_optimizer_calls=discarded,work_reference=self.work_reference,
                current_attempt_wall_seconds=time.perf_counter()-self.attempt_started,
                manifest=self.fair,status=('SMOKE_COMPLETE' if self.smoke else
                    'PILOT_COMPLETE' if self.pilot else 'COMPLETE'),
                time_budget_censored_by_step_ceiling=bool(self.budget_seconds is not None and
                    self.step==self.total_steps and self.compute.seconds<self.budget_seconds),
                budget_overshoot_seconds=max(0,self.compute.seconds-(self.budget_seconds or self.compute.seconds)))
            torch.save(dict(model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),summary=summary),self.path/'final.pt')
            atomic_json(self.path/'summary.json',summary)
            atomic_json(self.path/'losses.json',self.logs if self.method not in ADAPTIVE else
                        (self.backend.trajectory if self.benchmark=='kovasznay' else self.backend.loss_rows))
            if self.method in ADAPTIVE:
                kovasznay = self.benchmark == "kovasznay"
                atomic_json(self.path/'decisions.json',self.backend.decisions if kovasznay else self.backend.decision_rows)
                atomic_json(self.path/'allocations.json',self.backend.allocations if kovasznay else self.backend.allocation_history)
            if self.operator_rows:
                atomic_json(self.path/"numerical_stencils.json", self.operator_rows)
            if self.policy_rows:
                atomic_json(self.path/"policy_updates.json", self.policy_rows)
            atomic_json(self.path/'status.json',dict(status=summary['status']))
            (self.path/'attempts').mkdir(exist_ok=True)
            atomic_json(self.path/'attempts'/f'{self.attempt_id}.json',dict(status=summary['status'],
                compute=self.compute.state_dict(),committed_steps=self.step))
            atomic_json(self.path/'artifact_manifest.json',{
                p.relative_to(self.path).as_posix():file_sha(p) for p in self.path.rglob('*')
                if p.is_file() and p.name!='artifact_manifest.json' and not p.name.endswith('.tmp')})
            return clean(summary)
        except BaseException as error:
            row=dict(status='INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',
                error=repr(error),committed_steps=self.step,compute=self.compute.state_dict())
            atomic_json(self.path/'status.json',row)
            (self.path/'attempts').mkdir(exist_ok=True)
            atomic_json(self.path/'attempts'/f'{self.attempt_id}.json',row)
            # The last atomic checkpoint is kept; no partial V2 probe is represented as retained.
            raise
