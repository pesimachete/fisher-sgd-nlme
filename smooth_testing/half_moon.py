import functools
import os

import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import logsumexp
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

RADIUS = 60.0
NOISE_STD = 8.0
NUM_QUADRATURE_NODES = 512


def moon_curve(angle, center, radius=RADIUS):
    return center + radius * jnp.stack([1.0 - jnp.cos(angle), 0.5 - jnp.sin(angle)], axis=-1)


@functools.partial(jax.jit, static_argnums=(1,))
def generate_half_moon_data(center, n, prng_key, radius=RADIUS, noise_std=NOISE_STD):
    key_angle, key_noise = jr.split(prng_key)
    angle = jr.uniform(key_angle, shape=(n,)) * jnp.pi
    return moon_curve(angle, center, radius) + jr.normal(key_noise, shape=(n, 2)) * noise_std


def _gauss_legendre_on_half_circle(num_nodes):
    nodes, weights = np.polynomial.legendre.leggauss(num_nodes)
    angles = 0.5 * jnp.pi * (jnp.asarray(nodes) + 1.0)
    log_weights = jnp.log(0.5 * jnp.pi * jnp.asarray(weights))
    return angles, log_weights


@jax.jit
def half_moon_log_prob(x, center, radius=RADIUS, noise_std=NOISE_STD):
    """log p(x) = log (1/pi) int_0^pi N(x; m(a), sigma^2 I) da, by Gauss-Legendre quadrature."""
    angles, log_weights = _gauss_legendre_on_half_circle(NUM_QUADRATURE_NODES)
    means = moon_curve(angles, center, radius)
    squared_dist = jnp.sum((x[..., None, :] - means) ** 2, axis=-1)
    log_gaussian = -jnp.log(2.0 * jnp.pi * noise_std**2) - 0.5 * squared_dist / noise_std**2
    return logsumexp(log_gaussian + log_weights, axis=-1) - jnp.log(jnp.pi)


def main():
    output_dir = "half_moon_outputs"
    os.makedirs(output_dir, exist_ok=True)

    center = jnp.array([500.0, 150.0])
    samples = generate_half_moon_data(center, 10000, jr.PRNGKey(42))

    margin = 4.0 * NOISE_STD
    x_grid = jnp.linspace(center[0] - margin, center[0] + 2.0 * RADIUS + margin, 300)
    y_grid = jnp.linspace(center[1] - 0.5 * RADIUS - margin, center[1] + 0.5 * RADIUS + margin, 300)
    grid_x, grid_y = jnp.meshgrid(x_grid, y_grid)
    grid_points = jnp.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
    density = jnp.exp(half_moon_log_prob(grid_points, center)).reshape(grid_x.shape)

    cell_area = (x_grid[1] - x_grid[0]) * (y_grid[1] - y_grid[0])
    print(f"Riemann sum of pdf over grid: {float(density.sum() * cell_area):.5f}")

    fig, (ax_samples, ax_pdf) = plt.subplots(1, 2, figsize=(13, 5))
    ax_samples.scatter(samples[:, 0], samples[:, 1], s=1, alpha=0.3)
    ax_samples.set_title("Half-moon samples (n=10000)")
    contour = ax_pdf.contourf(grid_x, grid_y, density, levels=50, cmap="viridis")
    fig.colorbar(contour, ax=ax_pdf, label="p(x)")
    ax_pdf.set_title("True half-moon pdf")
    for ax in (ax_samples, ax_pdf):
        ax.set_xlabel("inflexion")
        ax.set_ylabel("tau")
        ax.set_xlim(x_grid[0], x_grid[-1])
        ax.set_ylim(y_grid[0], y_grid[-1])
        ax.set_aspect("equal")
    fig.tight_layout()
    figure_path = os.path.join(output_dir, "half_moon_samples_and_pdf.png")
    fig.savefig(figure_path, dpi=150)
    print(f"Saved figure to {figure_path}")


if __name__ == "__main__":
    main()
