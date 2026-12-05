"""Verified loss policies; legacy raw experiments and classes are untouched."""
import torch
from src.losses.modern_baselines import ReLoBRaLoWeights


class ReLoBRaLo(ReLoBRaLoWeights):
    """Published two-reference recurrence, reusing legacy state/RNG interface."""
    def __init__(self,names,temperature=1.,alpha=.999,random_lookback_probability=1.,seed=0):
        if temperature<=0 or not 0<=alpha<=1 or not 0<=random_lookback_probability<=1:
            raise ValueError('Invalid ReLoBRaLo temperature/EMA/lookback parameters')
        super().__init__(names,temperature,alpha,random_lookback_probability,seed)
    def update(self, losses, rho=None):
        values = torch.stack([losses[n].detach().float().cpu() for n in self.names])
        if not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError('Losses must be finite and nonnegative')
        if self.initial is None:
            self.initial = values.clone()
            self.previous = values.clone()
            return self.as_dict()
        if rho is None:
            rho = float(torch.rand((), generator=self.generator) < self.random_lookback_probability)
        alpha = 0.0 if getattr(self, 'updates', 0) == 0 else self.alpha
        n = len(values)
        step = n * torch.softmax(values / (self.temperature * self.previous + 1e-12), dim=0)
        initial = n * torch.softmax(values / (self.temperature * self.initial + 1e-12), dim=0)
        self.weights = alpha * (rho * self.weights + (1-rho) * initial) + (1-alpha) * step
        self.previous = values.clone()
        self.updates = getattr(self, 'updates', 0) + 1
        return self.as_dict()

    def state_dict(self):
        return {k: getattr(self, k, None) for k in ('initial','previous','weights','updates')} | {
            'generator': self.generator.get_state(), 'names':self.names}

    def load_state_dict(self, state):
        for k, v in state.items():
            if k == 'generator': self.generator.set_state(v.cpu())
            else: setattr(self, k, v)


def residual_gradient_penalty(residuals, coords):
    """gPINN squared gradients of signed governing residuals in all input axes."""
    terms = []
    for residual in residuals:
        gradient = torch.autograd.grad(residual, coords, torch.ones_like(residual),
                                       create_graph=True, retain_graph=True)[0]
        terms.append(gradient.square().sum(1).mean())
    return sum(terms)


class QuadraticAttention:
    """SA-PINN saddle optimization, m(lambda)=lambda^2; fixed point identities.

    Unlike legacy normalized softplus attention this retains unbounded masks.
    New collocations explicitly reset PDE masks and their optimizer state.
    IC masks persist; BC and permitted sparse-data coefficients remain fixed,
    following the official Allen–Cahn example's masked PDE/IC choice.
    """
    def __init__(self, pointwise, seed, lr=.005, initial_scale=100.):
        if lr<=0 or initial_scale<=0:raise ValueError('Attention LR and initial scale must be positive')
        generator = torch.Generator().manual_seed(seed)
        self.masks = {n: torch.nn.Parameter(torch.rand(v.shape, generator=generator,
                      dtype=v.dtype).to(v.device)*(initial_scale if n=='ic' else 1.))
                      for n,v in pointwise.items() if n in {'pde','momentum_u','momentum_v','continuity','ic'}}
        self.optimizer = torch.optim.Adam(list(self.masks.values()), lr=lr,
                                         betas=(.99,.999),eps=1e-7,maximize=True)

    def reduce(self, pointwise):
        return {n: (self.masks[n].square() * v).mean() if n in self.masks else v.mean()
                for n,v in pointwise.items()}

    def state_dict(self):
        return dict(masks={n:p.detach().clone() for n,p in self.masks.items()},
                    optimizer=self.optimizer.state_dict())

    def load_state_dict(self, state):
        with torch.no_grad():
            for n,p in self.masks.items(): p.copy_(state['masks'][n])
        self.optimizer.load_state_dict(state['optimizer'])


class HistoricalAttention(QuadraticAttention):
    """Legacy Table 10 softplus PDE/BC attention, reset at each new batch."""
    def __init__(self, pointwise, lr=.01, maximum=20., logit_limit=8.):
        self.masks = {n: torch.nn.Parameter(torch.zeros_like(pointwise[n])) for n in ("pde", "bc")}
        self.optimizer = torch.optim.Adam(self.masks.values(), lr=lr, maximize=True)
        self.maximum, self.logit_limit = maximum, logit_limit

    def reduce(self, pointwise):
        from src.losses.modern_baselines import positive_attention
        return {n: (positive_attention(self.masks[n], self.maximum) * v).mean()
                if n in self.masks else v.mean() for n, v in pointwise.items()}

    def clamp(self):
        with torch.no_grad():
            for logits in self.masks.values():
                logits.clamp_(-self.logit_limit, self.logit_limit)


def inverse_gradient_weights(terms, parameters, base, current, ema=.9, minimum=.05, maximum=20.):
    from src.losses.modern_baselines import loss_gradient_norm
    names = [name for name in terms if base.get(name, 0.) > 0]
    norms = {name: loss_gradient_norm(terms[name], parameters) for name in names}
    if not norms or any(not 0 <= value < float("inf") for value in norms.values()):
        raise FloatingPointError("Invalid historical gradient norms")
    target = sum(norms.values()) / len(norms)
    proposed = {n: min(maximum, max(minimum, target / max(norm, 1e-12)))
                for n, norm in norms.items()}
    scale = sum(base[n] for n in names) / sum(proposed.values())
    return {n: ema * current[n] + (1 - ema) * scale * proposed[n] for n in names}
