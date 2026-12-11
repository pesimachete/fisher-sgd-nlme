import functools

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)

RADIUS = 60.0
NOISE_STD = 8.0
NUM_QUADRATURE_NODES = 512


def ring_curve(angle, center, radius=RADIUS):
    """Point on the full circle at given angle(s)."""
    return center + radius * jnp.stack([jnp.cos(angle), jnp.sin(angle)], axis=-1)


@functools.partial(jax.jit, static_argnums=(1,))
def generate_ring_data(center, n, prng_key, radius=RADIUS, noise_std=NOISE_STD):
    """Uniform distribution on a full circle of given radius, with isotropic Gaussian noise."""
    key_angle, key_noise = jr.split(prng_key)
    angle = jr.uniform(key_angle, shape=(n,)) * 2.0 * jnp.pi
    return ring_curve(angle, center, radius) + jr.normal(key_noise, shape=(n, 2)) * noise_std


def _gauss_legendre_on_full_circle(num_nodes):
    """Gauss-Legendre nodes and log-weights mapped to [0, 2*pi]."""
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    angles = jnp.pi * (jnp.asarray(nodes) + 1.0)          # [0, 2*pi]
    log_weights = jnp.log(jnp.pi * jnp.asarray(weights))  # Jacobian = pi
    return angles, log_weights


@jax.jit
def ring_log_prob(x, center, radius=RADIUS, noise_std=NOISE_STD):
    """log p(x) = log (1/2pi) int_0^{2pi} N(x; m(a), sigma^2 I) da,
    via Gauss-Legendre quadrature on the full circle.
    """
    angles, log_weights = _gauss_legendre_on_full_circle(NUM_QUADRATURE_NODES)
    means = ring_curve(angles, center, radius)              # (Q, 2)
    squared_dist = jnp.sum((x[..., None, :] - means) ** 2, axis=-1)
    log_gaussian = -jnp.log(2.0 * jnp.pi * noise_std**2) - 0.5 * squared_dist / noise_std**2
    return logsumexp(log_gaussian + log_weights, axis=-1) - jnp.log(2.0 * jnp.pi)
