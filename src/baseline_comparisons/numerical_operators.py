
"""Differentiable numerical residuals for the matched Kovasznay operator study."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
import torch


@dataclass
class NumericalStencil:
    support: torch.Tensor | None
    neighbors: torch.Tensor | None
    coefficients: torch.Tensor
    condition_max: float
    closure_centers: int = 0

    def derivatives(self, model, centers):
        base = model(centers)
        if self.neighbors is None:
            values = model(self.support.reshape(-1, 2)).reshape(len(centers), -1, base.shape[-1])
        else:
            values = base[self.neighbors]
        differences = values - base[:, None, :]
        derivatives = torch.einsum("nks,nsc->nkc", self.coefficients, differences.to(torch.float64))
        return base, derivatives.to(base.dtype)

    def residuals(self, model, centers, nu):
        values, derivative = self.derivatives(model, centers)
        u, v = values[:, 0:1], values[:, 1:2]
        dx, dy, dxx, dyy = derivative.unbind(1)
        laplacian = dxx + dyy
        return {
            "f_u": u * dx[:, 0:1] + v * dy[:, 0:1] + dx[:, 2:3] - nu * laplacian[:, 0:1],
            "f_v": u * dx[:, 1:2] + v * dy[:, 1:2] + dy[:, 2:3] - nu * laplacian[:, 1:2],
            "f_c": dx[:, 0:1] + dy[:, 1:2],
        }


def finite_difference(centers, bounds, spacing):
    # Two distinct offsets centrally, three inward near a wall. The central
    # third slot repeats an interior point with zero coefficient.
    lower = centers.new_tensor(bounds[::2])
    upper = centers.new_tensor(bounds[1::2])
    if spacing <= 0 or 4 * spacing > (upper - lower).min():
        raise ValueError("FD spacing is incompatible with the domain")
    points = centers.detach().cpu().double().numpy()
    left = (points - spacing < np.asarray(bounds[::2]))
    right = (points + spacing > np.asarray(bounds[1::2]))
    inward = left | right
    sign = np.where(right, -1., 1.)
    shape = (len(points), 2, 3)
    offsets = np.where(inward[..., None], sign[..., None] * np.array([1., 2., 3.]),
                       np.broadcast_to([-1., 1., 1.], shape))
    first = np.where(inward[..., None], sign[..., None] * np.array([3., -1.5, 1/3]),
                     np.broadcast_to([-.5, .5, 0.], shape)) / spacing
    second = np.where(inward[..., None], np.array([-5., 4., -1.]),
                      np.broadcast_to([1., 1., 0.], shape)) / spacing**2
    support = np.broadcast_to(points[:, None, :], (len(points), 6, 2)).copy()
    support[:, :3, 0] += spacing * offsets[:, 0]
    support[:, 3:, 1] += spacing * offsets[:, 1]
    coeff = np.zeros((len(points), 4, 6))
    coeff[:, 0, :3], coeff[:, 1, 3:] = first[:, 0], first[:, 1]
    coeff[:, 2, :3], coeff[:, 3, 3:] = second[:, 0], second[:, 1]
    return NumericalStencil(centers.new_tensor(support), None,
                            torch.as_tensor(coeff, device=centers.device), 1.,
                            int(inward.any(axis=1).sum()))


def least_squares_difference(centers, neighbor_count=18, condition_limit=1e5):
    """Fit a weighted cubic Taylor polynomial on the same scattered centers."""
    coordinates = centers.detach().cpu().double().numpy()
    if not 9 <= neighbor_count < len(coordinates):
        raise ValueError("LSFD requires at least nine non-self neighbors")
    distances, ids = cKDTree(coordinates).query(coordinates, k=neighbor_count + 1, workers=1)
    if not np.array_equal(ids[:, 0], np.arange(len(coordinates))) or (distances[:, 1] <= 0).any():
        raise ValueError("LSFD centers must be distinct")
    distances, ids = distances[:, 1:], ids[:, 1:]
    radius = distances[:, -1:]
    x, y = ((coordinates[ids] - coordinates[:, None]) / radius[:, :, None]).transpose(2, 0, 1)
    basis = np.stack([x, y, x*x/2, y*y/2, x*y, x**3/6, x*x*y/2, x*y*y/2, y**3/6], axis=2)
    weights = np.exp(-2 * (distances / radius)**2)
    weighted_basis = basis * weights[:, :, None]
    u, singular, vt = np.linalg.svd(weighted_basis, full_matrices=False)
    conditions = np.divide(singular[:, 0], singular[:, -1], out=np.full(len(ids), np.inf),
                           where=singular[:, -1] > 0)
    if conditions.max() > condition_limit:
        raise ValueError(f"Ill-conditioned LSFD stencil (maximum {conditions.max():.5g})")
    inverse = (vt.transpose(0, 2, 1) / singular[:, None, :]) @ u.transpose(0, 2, 1)
    coefficient = inverse[:, :4] * weights[:, None, :]
    coefficient[:, :2] /= radius[:, :, None]
    coefficient[:, 2:] /= radius[:, :, None]**2
    return NumericalStencil(None, torch.as_tensor(ids, device=centers.device),
                            torch.as_tensor(coefficient, device=centers.device),
                            float(conditions.max()))
