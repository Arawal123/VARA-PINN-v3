"""Actual call/point instrumentation, including discarded V2 probes.

Counts are resource proxies, not FLOPs. Instrumentation is scoped and restored
even on interruption. Only single-process sequential training is supported.
"""
from contextlib import ExitStack, contextmanager
from collections import Counter
import sys
import time
from unittest.mock import patch
import torch


class ComputeAccounting:
    def __init__(self, model, optimizer, device):
        self.model, self.optimizer, self.device = model, optimizer, device
        self.counts = Counter()
        self.seconds = 0.0
        self.phase_seconds = Counter()
        self.phase_counts = {}
        self.phases = []

    def sync(self):
        if self.device.type == 'cuda': torch.cuda.synchronize(self.device)

    def __enter__(self):
        self.stack = ExitStack()
        backward, grad, step = torch.Tensor.backward, torch.autograd.grad, self.optimizer.step
        def counted_backward(tensor, *a, **kw):
            self.counts['backward_calls'] += 1
            return backward(tensor, *a, **kw)
        def counted_grad(*a, **kw):
            self.counts['autograd_queries'] += 1
            if self.phases:
                self.phase_counts.setdefault(self.phases[-1], Counter())["autograd_queries"] += 1
            return grad(*a, **kw)
        def counted_step(*a, **kw):
            self.counts['model_optimizer_calls'] += 1
            return step(*a, **kw)
        self.stack.enter_context(patch.object(torch.Tensor, 'backward', counted_backward))
        self.stack.enter_context(patch.object(torch.autograd, 'grad', counted_grad))
        self.stack.enter_context(patch.object(self.optimizer, 'step', counted_step))
        from src.physics.navier_stokes import navier_stokes_residuals
        from src.pde_generalization.residuals import compute_residuals
        originals = {navier_stokes_residuals, compute_residuals}
        def wrapper(fn):
            def call(model, points, *a, **kw):
                self.counts['residual_calls'] += 1
                self.counts['residual_points'] += len(points)
                if self.phases:
                    self.phase_counts.setdefault(self.phases[-1], Counter())["residual_points"] += len(points)
                return fn(model, points, *a, **kw)
            return call
        for module_name, module in list(sys.modules.items()):
            if module_name.startswith('src.'):
                for name, value in list(vars(module).items()):
                    if callable(value) and any(value is fn for fn in originals):
                        self.stack.enter_context(patch.object(module, name, wrapper(value)))
        def forward(module, args):
            self.counts['model_forward_calls'] += 1
            self.counts['model_forward_points'] += len(args[0])
        handle = self.model.register_forward_pre_hook(forward)
        self.stack.callback(handle.remove)
        self.sync()
        self.started = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.sync()
        self.seconds += time.perf_counter() - self.started
        return self.stack.__exit__(*args)

    def exhausted(self, budget):
        if budget is None:
            return False
        self.sync()
        return self.seconds + time.perf_counter() - self.started >= budget

    @contextmanager
    def phase(self, name):
        self.phases.append(name)
        started = time.perf_counter()
        try:
            yield
        finally:
            self.phase_seconds[name] += time.perf_counter() - started
            self.phases.pop()

    def state_dict(self):
        return dict(counts=dict(self.counts), seconds=self.seconds, phase_seconds=dict(self.phase_seconds),
                    phase_counts={name: dict(counts) for name, counts in self.phase_counts.items()})
