"""Small, differentiable CPU/GPU primitives; no upstream code copied."""
import torch
from scipy.optimize import linear_sum_assignment


def spd_power(matrix, power):
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError('Expected square matrix')
    if not torch.allclose(matrix, matrix.T):
        raise ValueError('Expected symmetric matrix')
    values, vectors = torch.linalg.eigh(matrix)
    if torch.any(values <= 0):
        raise ValueError('Expected positive definite matrix')
    return (vectors * values.pow(power)) @ vectors.T


def gaussian_ot_matrix(cov0, cov1):
    half = spd_power(cov0, .5)
    invhalf = spd_power(cov0, -.5)
    return invhalf @ spd_power(half @ cov1 @ half, .5) @ invhalf


def gaussian_ot_field(t, x, mean0, mean1, matrix):
    """Scalar time; rows of x are independent samples."""
    eye = torch.eye(matrix.shape[0], dtype=x.dtype, device=x.device)
    b = (1 - t) * eye + t * matrix
    centered = x - ((1 - t) * mean0 + t * mean1)
    initial_centered = torch.linalg.solve(b, centered.T).T
    return mean1 - mean0 + initial_centered @ (matrix - eye).T


def independent_gaussian(t, x, mean0, mean1, cov0, cov1, sigma=0.):
    """Conditional mean and covariance of U for constant-noise interpolant."""
    eye = torch.eye(cov0.shape[0], dtype=x.dtype, device=x.device)
    cov_t = (1 - t)**2 * cov0 + t**2 * cov1 + sigma**2 * eye
    cross = t * cov1 - (1 - t) * cov0
    gain = torch.linalg.solve(cov_t, cross.T).T
    mean_t = (1 - t) * mean0 + t * mean1
    velocity = mean1 - mean0 + (x - mean_t) @ gain.T
    conditional_cov = cov0 + cov1 - gain @ cross.T
    return velocity, conditional_cov


def couple_exact(x0, x1):
    """Balanced empirical quadratic OT as one bijection, without resampling."""
    if x0.ndim != 2 or x0.shape != x1.shape or len(x0) == 0:
        raise ValueError('Expected nonempty equal-shaped (batch, dimension) inputs')
    cost = torch.cdist(x0.detach().double(), x1.detach().double()).square().cpu().numpy()
    rows, cols = linear_sum_assignment(cost)
    return x0[torch.as_tensor(rows, device=x0.device)], x1[torch.as_tensor(cols, device=x1.device)]


def conditional_path(x0, x1, t, sigma=0., noise=None):
    if x0.shape != x1.shape or x0.ndim != 2:
        raise ValueError('Expected equal (batch, dimension) endpoints')
    if t.ndim == 1:
        t = t[:, None]
    if t.ndim > 0 and t.shape not in [(len(x0), 1), (1, 1)]:
        raise ValueError('Expected scalar time or one time per sample')
    if sigma < 0 or torch.any((t < 0) | (t > 1)):
        raise ValueError('Invalid time or noise scale')
    if sigma and (noise is None or noise.shape != x0.shape):
        raise ValueError('Explicit correctly shaped noise required for sigma > 0')
    xt = (1 - t) * x0 + t * x1
    if sigma:
        xt = xt + sigma * noise
    return xt, x1 - x0


def acceleration(field, t, x):
    """Joint JVP in direction (1,v), retaining parameter dependence of v.

    field must be sample-independent (no batch-coupling layers), deterministic,
    and differentiable. t can be scalar or batch-by-one.
    """
    v = field(t, x)
    return torch.func.jvp(field, (t, x), (torch.ones_like(t), v))[1]


def acceleration_fd(field, t, x, epsilon):
    if epsilon <= 0 or torch.any(t < 0) or torch.any(t + epsilon > 1):
        raise ValueError('Forward difference must stay inside [0,1]')
    v = field(t, x)
    return (field(t + epsilon, x + epsilon * v) - v) / epsilon


def integrate_fixed(field, x0, steps, method='euler', t0=0., t1=1.):
    if not isinstance(steps, int) or steps < 1 or t1 <= t0:
        raise ValueError('Positive steps and time interval required')
    if method not in ('euler', 'heun'):
        raise ValueError('Unknown method')
    h = (t1 - t0) / steps
    x = x0.clone()
    path = [x]
    for i in range(steps):
        t = x.new_tensor(t0 + i * h)
        k1 = field(t, x)
        if method == 'heun':
            k2 = field(t + h, x + h * k1)
            x = x + h * (k1 + k2) / 2
        else:
            x = x + h * k1
        path.append(x)
    return torch.stack(path), steps * (2 if method == 'heun' else 1)


def sliced_w2(x, y, directions):
    if x.ndim != 2 or x.shape != y.shape or len(x) == 0:
        raise ValueError('Equal nonempty empirical samples required')
    if directions.ndim != 2 or directions.shape[1] != x.shape[1] or not len(directions):
        raise ValueError('Directions must have shape (projections, dimension)')
    norms = torch.linalg.vector_norm(directions, dim=1, keepdim=True)
    if torch.any(norms == 0):
        raise ValueError('Zero projection direction')
    directions = directions / norms
    px = torch.sort(x @ directions.T, dim=0).values
    py = torch.sort(y @ directions.T, dim=0).values
    return torch.mean((px - py)**2).sqrt()
