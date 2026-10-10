"""RoPINN neighborhood and trust calibration port (upstream MIT license).

Source: thuml/RoPINN@cc4d70826473e0a5cea88a81f8baac09f8c41a02,
1d_reaction_region_optimization.py. Adam replaces upstream L-BFGS to match V2.
The official positive offsets may cross domain edges; no clipping is applied.
"""
from collections import deque
import numpy as np
import torch


class RoPINN:
    def __init__(self, seed=0, initial_region=1e-4, sample_num=1, past_iterations=10):
        if initial_region < 0 or sample_num < 1 or past_iterations < 1:
            raise ValueError("Invalid RoPINN parameters")
        self.initial_region = float(initial_region)
        self.sample_num = int(sample_num)
        self.past_iterations = int(past_iterations)
        self.generator = torch.Generator().manual_seed(seed)
        self.history = deque(maxlen=self.past_iterations)
        self.gradient_variance = 1.0

    @property
    def radius(self):
        return float(np.clip(self.initial_region / self.gradient_variance, 0, .01))

    def sample(self, points):
        # Sample-major ordering matches torch.cat in the official example.
        samples=[]
        for _ in range(self.sample_num):
            offsets=torch.cat([torch.rand((len(points),1),generator=self.generator,
                               dtype=points.dtype) for axis in range(points.shape[1])],dim=1)
            samples.append(points+offsets.to(points.device)*self.radius)
        return torch.cat(samples,dim=0)

    def calibrate(self, closure_gradients):
        # Population std (ddof=0), mean absolute gradient, epsilon 1e-6.
        gradient = np.mean([g.detach().cpu().numpy() for g in closure_gradients], axis=0)
        self.history.append(gradient)
        values = np.asarray(self.history)
        variance = float((values.std(axis=0) / (np.abs(values).mean(axis=0) + 1e-6)).mean())
        if not np.isfinite(variance):
            raise FloatingPointError("Nonfinite RoPINN calibration")
        self.gradient_variance = variance if variance != 0 else 1.0

    def state_dict(self):
        return dict(generator=self.generator.get_state(), history=list(self.history),
                    gradient_variance=self.gradient_variance)

    def load_state_dict(self, state):
        self.generator.set_state(state['generator'].cpu())
        self.history = deque(state['history'], maxlen=self.past_iterations)
        self.gradient_variance = state['gradient_variance']
