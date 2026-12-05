
"""OpenReview PaRS adaptation. The ACS version remains a separate unavailable arm."""
from collections import deque
import numpy as np
import torch

OBSERVATION_TERMS = ("bc", "ic", "sparse_data")


def pareto_fronts(values):
    dominates = (values[:, None] <= values).all(2) & (values[:, None] < values).any(2)
    degree = dominates.sum(0)
    while (degree >= 0).any():
        front = np.flatnonzero(degree == 0)
        yield front
        degree -= dominates[front].sum(0)
        degree[front] = -1


def crowding_distance(values):
    distances = np.zeros(len(values))
    for column in values.T:
        order = np.argsort(column, kind="stable")
        spread = column[order[-1]] - column[order[0]]
        if spread:
            distances[order[[0, -1]]] = np.inf
            distances[order[1:-1]] += (column[order[2:]] - column[order[:-2]]) / spread
    return distances


def bounded_search(evaluate, center, rng, population, generations, radius):
    """NSGA-II rank/crowding survival, local blend crossover and Gaussian mutation."""
    parents = np.zeros((population, len(center)), dtype=np.float32)
    values = evaluate(center + parents)
    for _ in range(generations):
        ranks, distances = fitness(values)
        matched = rng.integers(len(parents), size=(population, 2, 2))
        left, right = matched[..., 0], matched[..., 1]
        prefer_left = (ranks[left] < ranks[right]) | ((ranks[left] == ranks[right]) &
                                                   (distances[left] >= distances[right]))
        pair = np.where(prefer_left, left, right)
        mix = rng.random((population, 1))
        children = parents[pair[:, 0]] * mix + parents[pair[:, 1]] * (1 - mix)
        children += rng.normal(0, radius / 3, size=children.shape)
        children = np.clip(children, -radius, radius).astype(np.float32)
        parents = np.concatenate((parents, children))
        values = np.concatenate((values, evaluate(center + children)))
        ranks, distances = fitness(values)
        selected = np.lexsort((np.arange(len(values)), -distances, ranks))[:population]
        parents, values = parents[selected], values[selected]
    return values[next(pareto_fronts(values))]


def fitness(values):
    ranks, distances = np.zeros(len(values), dtype=int), np.zeros(len(values))
    for rank, front in enumerate(pareto_fronts(values)):
        ranks[front] = rank
        distances[front] = crowding_distance(values[front])
    return ranks, distances


def pareto_weights(front, historical, temperature):
    spread = np.ptp(front, axis=0)
    normalized = np.divide(front - front.min(axis=0), spread,
                           out=np.zeros_like(front), where=spread > 0)
    # Eq. 9 uses sigma divided by the current/historical ratio, with zero floors.
    salience = normalized.std(axis=0) * np.maximum(historical, 1e-12) / front.mean(axis=0).clip(1e-12)
    logits = salience / temperature
    exp = np.exp(logits - logits.max())
    return len(logits) * exp / exp.sum()


def allocate_budget(probability, count):
    if count < len(probability):
        raise ValueError("Each PaRS region needs at least one residual point")
    expected = probability * (count - len(probability))
    counts = np.floor(expected).astype(int)
    order = np.argsort(-(expected - counts), kind="stable")
    counts[order[:count - len(probability) - counts.sum()]] += 1
    return counts + 1


def assign(points, centers):
    return ((points[:, None] - centers)**2).sum(axis=2).argmin(axis=1)


def cluster(points, count, rng):
    centers = points[rng.choice(len(points), count, replace=False)]
    for _ in range(50):
        labels = assign(points, centers)
        updated = np.stack([points[labels == i].mean(axis=0) if (labels == i).any() else centers[i]
                            for i in range(count)])
        if np.array_equal(updated, centers):
            return centers
        centers = updated
    return centers


class PaRS:
    def __init__(self, *, regions=3, population=12, generations=4, window=100,
                 radius=.01, data_threshold=.001, gamma=2., objective_points=64):
        if min(regions, population, window, objective_points) < 2 or generations < 1 or radius <= 0:
            raise ValueError("Invalid OpenReview PaRS settings")
        self.regions, self.population, self.generations = regions, population, generations
        self.radius, self.threshold, self.gamma = radius, data_threshold, gamma
        self.objective_points = objective_points
        self.centers = self.weights = None
        self.history = deque(maxlen=window)

    def objectives(self, pointwise, labels):
        residual = pointwise["pde"].reshape(-1)
        return torch.stack([residual[labels == i].mean() for i in range(self.regions)] +
                           [pointwise[name].mean() for name in OBSERVATION_TERMS])

    def sample(self, run, batch, counts):
        points = []
        for region, count in enumerate(counts):
            pieces = []
            need = int(count)
            for _ in range(100):
                pool = run.backend._sample_uniform(max(128, 4 * need), run.rng)
                valid = assign(pool.detach().cpu().numpy(), self.centers) == region
                take = pool[torch.as_tensor(valid, device=pool.device)][:need]
                pieces.append(take)
                need -= len(take)
                if need == 0:
                    break
            if need:
                raise RuntimeError(f"PaRS Voronoi region {region} could not supply {count} draws")
            points.append(torch.cat(pieces))
        batch["interior"] = torch.cat(points)

    def refresh(self, run, batch):
        original = batch["interior"]
        if self.centers is None:
            self.centers = cluster(original.detach().cpu().numpy(), self.regions, run.rng)
            self.weights = np.ones(self.regions + len(OBSERVATION_TERMS))
            self.labels = assign(original.detach().cpu().numpy(), self.centers)
            return None
        old_batch = dict(run.batch)
        chosen = []
        for i in range(self.regions):
            indices = np.flatnonzero(self.labels == i)
            chosen.extend(run.rng.choice(indices, min(len(indices), self.objective_points), replace=False))
        objective_labels = self.labels[chosen]
        old_batch["interior"] = old_batch["interior"][chosen]
        parameters = list(run.model.parameters())
        current = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
        sizes = [p.numel() for p in parameters]

        def write(vector):
            with torch.no_grad():
                for target, value in zip(parameters, vector.split(sizes)):
                    target.copy_(value.view_as(target))

        def evaluate(vectors):
            results = []
            for vector in vectors:
                run.emit_progress(run.step, "PaRS evolutionary search")
                write(torch.as_tensor(vector, device=current.device, dtype=current.dtype))
                run.compute.counts["evolutionary_objective_evaluations"] += 1
                points, _ = run.pointwise(old_batch)
                values = self.objectives(points, objective_labels).detach().cpu().double().numpy()
                if not np.isfinite(values).all():
                    raise FloatingPointError("Nonfinite PaRS search objective")
                results.append(values)
            return np.stack(results)

        try:
            front = bounded_search(evaluate, current.cpu().numpy(), run.rng, self.population,
                                   self.generations, self.radius)
        finally:
            write(current)
        temperature = np.ones(front.shape[1])
        temperature[-1] = .5 if self.history[-1][-1] >= self.threshold else 1.
        self.weights = pareto_weights(front, np.min(self.history, axis=0), temperature)
        probability = self.weights[:self.regions] ** self.gamma
        if probability.sum() == 0:
            probability[:] = 1.
        counts = allocate_budget(probability / probability.sum(), len(original))
        self.sample(run, batch, counts)
        self.labels = np.repeat(np.arange(self.regions), counts)
        # A new sample changes regional objective values. The window now starts
        # on the new sample, and subsequent comparisons use a within-sample history.
        self.history.clear()
        return dict(weights=self.weights.tolist(), region_counts=counts.tolist(),
                    temperature=temperature.tolist(), front=front.tolist())

    def objective(self, pointwise):
        objectives = self.objectives(pointwise, self.labels)
        self.history.append(objectives.detach().cpu().double().numpy())
        return (objectives * objectives.new_tensor(self.weights)).sum()

    def state_dict(self):
        return {key: getattr(self, key, None) for key in ("centers", "weights", "history", "labels")}

    def load_state_dict(self, state):
        for name, value in state.items():
            setattr(self, name, value)
