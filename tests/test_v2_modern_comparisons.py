"""Cheap independent mathematical and matched-scaffold regression fixtures."""
from copy import deepcopy
import json
import numpy as np
import pytest
import torch
from src.baseline_comparisons.ropinn import RoPINN
from src.baseline_comparisons.rad import rad_probabilities,select_candidates
from src.baseline_comparisons.adapters import ReLoBRaLo,QuadraticAttention,residual_gradient_penalty
from src.baseline_comparisons.protocol import load_config,verify_pair
from src.baseline_comparisons.runner import ComparisonRun
from src.baseline_comparisons.statistics import paired_effect,holm
from src.baseline_comparisons.registry import validate
from src.training.kovasznay_v2_publication import digest
from src.losses.modern_baselines import loss_gradient_norm,positive_attention
from src.controllers.v2_controller import VARAV2Controller

torch.set_num_threads(2)
POLICY={'checkpoint_every':4,'rad':{'candidate_pool':40,'chunk_size':20}}


def test_ropinn_official_sampling_and_boundary():
    p=torch.tensor([[0.,1.],[.9,.99]],dtype=torch.float64)
    method=RoPINN(7,sample_num=3)
    generator=torch.Generator().manual_seed(7)
    expected=torch.cat([p+torch.cat([torch.rand((2,1),generator=generator,dtype=p.dtype)
                                   for _ in range(2)],1)*1e-4 for _ in range(3)])
    assert torch.equal(method.sample(p),expected)
    at_edge=method.sample(torch.ones_like(p))
    assert (at_edge>1).all()  # Official source allows positive extension, no boundary clipping.
    assert method.radius==1e-4


def test_ropinn_calibration_independent():
    r=RoPINN(past_iterations=2)
    history=[]
    for values in ([1.,2.,0.],[-2.,4.,0.],[4.,-1.,2.]):
        g=torch.tensor(values);r.calibrate([g]);history.append(np.array(values));history=history[-2:]
        a=np.array(history);v=(a.std(0)/(abs(a).mean(0)+1e-6)).mean()
        assert r.gradient_variance==pytest.approx(v if v else 1.)
        assert r.radius==pytest.approx(np.clip(1e-4/(v if v else 1),0,.01))
    state=deepcopy(r.state_dict());a=r.sample(torch.zeros(4,2));r.load_state_dict(state)
    assert torch.equal(a,r.sample(torch.zeros(4,2)))


def test_rad_formula_budget_and_greedy():
    r=np.array([0.,1.,2.,4.]);expected=(r**2/(r**2).mean()+1)
    assert np.allclose(rad_probabilities(r,2,1),expected/expected.sum())
    assert np.allclose(rad_probabilities(np.zeros(10)),.1)
    ids=select_candidates(r,3,np.random.default_rng(4))
    assert len(ids)==len(set(ids))==3
    assert select_candidates(r,2,np.random.default_rng(4),'rar_fixed').tolist()==[3,2]
    with pytest.raises(ValueError):rad_probabilities([float('nan')])
    with pytest.raises(ValueError):select_candidates(r,5,np.random.default_rng(0))


@pytest.mark.parametrize('rho',[0.,1.])
def test_relobralo_independent_recurrence(rho):
    obj=ReLoBRaLo(['a','b'],temperature=.5,alpha=.8)
    obj.update(dict(a=torch.tensor(2.),b=torch.tensor(4.)))
    obj.update(dict(a=torch.tensor(1.),b=torch.tensor(3.)),rho=rho)
    previous_weights=obj.weights.clone()
    losses=torch.tensor([.8,2.]);initial=torch.tensor([2.,4.]);prev=torch.tensor([1.,3.])
    a=2*torch.softmax(losses/(.5*initial+1e-12),0)
    b=2*torch.softmax(losses/(.5*prev+1e-12),0)
    expected=.8*(rho*previous_weights+(1-rho)*a)+.2*b
    obj.update(dict(a=losses[0],b=losses[1]),rho=rho)
    assert torch.allclose(obj.weights,expected)
    assert float(obj.weights.sum())==pytest.approx(2)
    state=deepcopy(obj.state_dict());result=obj.update(dict(a=losses[0],b=losses[1]))
    obj.load_state_dict(state);assert obj.update(dict(a=losses[0],b=losses[1]))==result


def test_attention_ascent_and_identity():
    values={'pde':torch.tensor([1.,9.])}
    a=QuadraticAttention(values,7,.01);before=a.masks['pde'].detach().clone()
    sum(a.reduce(values).values()).backward();a.optimizer.step()
    assert (a.masks['pde']>before).all()
    assert a.masks['pde'].grad[1]>a.masks['pde'].grad[0]
    logits=torch.zeros(2,requires_grad=True)
    loss=(positive_attention(logits)*values['pde']).mean();loss.backward()
    assert logits.grad[1]>0 and logits.grad[0]<0  # Legacy ascent correctly redistributes mass.


def test_signed_gpinn_derivatives_and_gradient_norm():
    x=torch.tensor([[1.,2.],[3.,4.]],requires_grad=True)
    r=x[:,0:1]**2+3*x[:,1:2]
    assert float(residual_gradient_penalty([r],x).detach())==pytest.approx(29.)
    p=torch.nn.Parameter(torch.tensor([2.,3.]))
    assert loss_gradient_norm(p.square().sum(),[p])==pytest.approx(np.sqrt(52))


@pytest.mark.parametrize('benchmark',['kovasznay','allen_cahn'])
def test_vanilla_exact_native_parity(tmp_path,benchmark):
    cfg=load_config(benchmark,999,'cpu',True)
    run=ComparisonRun(cfg,'vanilla',tmp_path/'comparison',POLICY,True)
    if benchmark=='kovasznay':
        from src.training.kovasznay_v2_publication import KovasznayV2PublicationTrainer
        native=KovasznayV2PublicationTrainer(cfg,'vanilla',tmp_path/'native')
        native.train_protocol()
    else:
        from src.pde_generalization.trainer import PDEGeneralizationTrainer
        native=PDEGeneralizationTrainer(cfg,'vanilla',tmp_path/'native')
        native._run_vanilla(native._schedule())
    result=run.run()
    assert digest(run.model.state_dict())==digest(native.model.state_dict())
    assert digest(run.optimizer.state_dict())==digest(native.optimizer.state_dict())
    assert result['compute']['counts']['model_optimizer_calls']==12
    assert result['compute']['counts']['backward_calls']==12


@pytest.mark.parametrize('benchmark',['kovasznay','allen_cahn','advection_diffusion'])
@pytest.mark.parametrize('method',['ropinn','rad','rar','rar_fixed','relobralo','self_adaptive','gpinn','vara_v2'])
def test_adapter_smoke_fairness(tmp_path,benchmark,method,monkeypatch):
    cfg=load_config(benchmark,999,'cpu',True)
    baseline=ComparisonRun(cfg,'vanilla',tmp_path/'vanilla',POLICY,True)
    run=ComparisonRun(cfg,method,tmp_path/method,POLICY,True)
    verify_pair(baseline.fair,run.fair)
    if method!='vara_v2':
        def forbidden(*a,**kw):raise AssertionError('Controller entered by a baseline')
        for name in ('candidates','rank','apply','evaluate'):
            monkeypatch.setattr(VARAV2Controller,name,forbidden)
    result=run.run()
    assert result['committed_steps']==12
    assert result['compute']['counts']['model_optimizer_calls']>=12
    assert result['compute']['counts']['residual_points']>0
    if method=='self_adaptive':assert result['compute']['counts']['auxiliary_optimizer_calls']==12
    if method=='rad':assert result['compute']['counts']['candidate_pool_points']==80


@pytest.mark.parametrize('method',['vanilla','ropinn','rad','relobralo','self_adaptive','gpinn'])
@pytest.mark.parametrize('benchmark',['kovasznay','allen_cahn'])
def test_exact_resume(tmp_path,method,benchmark):
    cfg=load_config(benchmark,999,'cpu',True)
    full=ComparisonRun(cfg,method,tmp_path/'full',POLICY,True);full.run()
    partial=ComparisonRun(cfg,method,tmp_path/'resume',POLICY,True)
    with partial.compute:
        partial.resample()
        for _ in range(3):
            if partial.step==2:partial.resample()
            partial.train_step()
    partial.checkpoint()
    resumed=ComparisonRun(cfg,method,tmp_path/'resume',POLICY,True,resume=True);resumed.run()
    assert digest(full.model.state_dict())==digest(resumed.model.state_dict())
    assert digest(full.optimizer.state_dict())==digest(resumed.optimizer.state_dict())
    assert full.logs==resumed.logs


def test_manifest_rejects_unpaired_and_run_protection(tmp_path):
    cfg=load_config('allen_cahn',0,'cpu',True)
    a=ComparisonRun(cfg,'vanilla',tmp_path/'a',POLICY,True)
    b=deepcopy(a.fair);b['observation_hash']='wrong'
    with pytest.raises(ValueError,match='observation_hash'):verify_pair(a.fair,b)
    with pytest.raises(FileExistsError):ComparisonRun(cfg,'vanilla',tmp_path/'a',POLICY,True)
    with pytest.raises(NotImplementedError):validate('allen_cahn','pars')
    with pytest.raises(ValueError):validate('cavity','ropinn')


@pytest.mark.parametrize('benchmark',['kovasznay','allen_cahn'])
def test_vara_exact_native_parity_and_resume(tmp_path,benchmark):
    cfg=load_config(benchmark,999,'cpu',True)
    full=ComparisonRun(cfg,'vara_v2',tmp_path/'full',POLICY,True);full.run()
    if benchmark=='kovasznay':
        from src.training.kovasznay_v2_publication import KovasznayV2PublicationTrainer
        native=KovasznayV2PublicationTrainer(cfg,'vara_v2',tmp_path/'native');native.train_protocol()
    else:
        from src.pde_generalization.trainer import PDEGeneralizationTrainer
        native=PDEGeneralizationTrainer(cfg,'vara_v2',tmp_path/'native');native._run_vara(native._schedule())
    assert digest(full.model.state_dict())==digest(native.model.state_dict())
    assert digest(full.optimizer.state_dict())==digest(native.optimizer.state_dict())
    partial=ComparisonRun(cfg,'vara_v2',tmp_path/'partial',POLICY,True)
    # Interrupt at the first complete retained block, after its atomic save.
    checkpoint=partial.checkpoint
    def interrupt(active=False):
        checkpoint(active)
        if partial.step==7:raise KeyboardInterrupt()
    partial.checkpoint=interrupt
    with pytest.raises(KeyboardInterrupt):partial.run()
    resumed=ComparisonRun(cfg,'vara_v2',tmp_path/'partial',POLICY,True,resume=True);resumed.run()
    assert digest(full.model.state_dict())==digest(resumed.model.state_dict())
    assert digest(full.optimizer.state_dict())==digest(resumed.optimizer.state_dict())
    assert full.compute.counts['model_optimizer_calls']==resumed.compute.counts['model_optimizer_calls']


def test_compute_budget_commits_and_no_dense_training(tmp_path,monkeypatch):
    cfg=load_config('kovasznay',999,'cpu',True)
    a=ComparisonRun(cfg,'ropinn',tmp_path/'budget',POLICY,True,budget_seconds=.05)
    from src.physics.kovasznay import KovasznayFlow
    with monkeypatch.context() as m:
        def forbidden(*a,**kw):raise AssertionError('Dense analytical fields accessed during optimization')
        m.setattr(KovasznayFlow,'exact_np',forbidden);m.setattr(KovasznayFlow,'exact_torch',forbidden)
        with a.compute:a.train_baseline()
    assert a.step<12
    assert a.compute.counts['model_optimizer_calls']==a.step


def test_statistics_exact_and_correction():
    result=paired_effect([1]*5,[2]*5,resamples=100)
    assert result['bootstrap_ci']==[-1.,-1.]
    assert result['exact_sign_flip_p']==.0625
    assert result['exact_sign_test_p']==.0625
    assert result['favorable']==5
    assert holm({'a':.01,'b':.04,'c':.03})=={'a':.03,'c':.06,'b':.06}


def test_ropinn_small_official_reaction_objective():
    # Official example kernel: u_t - 5*u*(1-u), on positive sampled regions.
    r=RoPINN(seed=23,sample_num=4)
    points=torch.tensor([[.2,.1],[.7,.9]],dtype=torch.float64)
    sampled=r.sample(points).requires_grad_(True)
    a=torch.nn.Parameter(torch.tensor(.4,dtype=torch.float64))
    b=torch.nn.Parameter(torch.tensor(.8,dtype=torch.float64))
    u=torch.sigmoid(a*sampled[:,0:1]+b*sampled[:,1:2])
    ut=torch.autograd.grad(u,sampled,torch.ones_like(u),create_graph=True)[0][:,1:2]
    actual=(ut-5*u*(1-u)).square().mean()
    expected=((b-5)*u*(1-u)).square().mean()
    assert torch.allclose(actual,expected,atol=1e-14)
    g=torch.autograd.grad(actual,[a,b],retain_graph=True)
    reference=torch.autograd.grad(expected,[a,b])
    assert all(torch.allclose(x,y,atol=1e-14) for x,y in zip(g,reference))


def test_artifact_verification_and_tamper(tmp_path):
    from scripts.package_v2_modern_comparisons import verify_study,package
    cfg=load_config('allen_cahn',999,'cpu',True)
    root=tmp_path/'study'
    root.mkdir()
    (root/'plan.json').write_text(json.dumps(dict(seeds=[999],methods=['vanilla'],smoke=True)))
    run=ComparisonRun(cfg,'vanilla',root/'seed_999'/'vanilla',POLICY,True);run.run()
    assert verify_study(root)['status']=='COMPLETE'
    assert package(root,tmp_path/'archive.zip')['status']=='COMPLETE'
    (run.path/'losses.json').write_text('tampered')
    with pytest.raises(ValueError,match='checksum'):verify_study(root)


def test_aggregation_declared_family_and_missing_seeds(tmp_path):
    from scripts.aggregate_v2_modern_comparisons import aggregate
    from src.baseline_comparisons.protocol import manifest
    plan=dict(benchmark='allen_cahn',methods=['vara_v2','vanilla'],seeds=list(range(5)),
              smoke=False,mode='final')
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    for seed in range(5):
        fair={k:str(seed) for k in ('benchmark','seed','contract_hash','initialization_hash',
            'initial_optimizer_hash','observation_hash','evaluation_grid_hash','reference_definition_hash')}
        for method,error in [('vara_v2',1.),('vanilla',2.)]:
            folder=tmp_path/f'seed_{seed}'/method;folder.mkdir(parents=True)
            (folder/'summary.json').write_text(json.dumps(dict(manifest=fair,status='COMPLETE',
                metrics={'allen_cahn_u_rel_l2':error},compute={'seconds':1.,'counts':{}})))
    result=aggregate(tmp_path)
    assert result['comparisons']['vanilla']['holm_p']==.0625
    assert result['comparisons']['vanilla']['reference_training_seconds']['mean']==1.
    (tmp_path/'seed_4'/'vanilla'/'summary.json').unlink()
    result=aggregate(tmp_path)
    assert result['status']=='INCOMPLETE' and 'comparisons' not in result
