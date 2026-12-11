import functools

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm

jax.config.update("jax_enable_x64", True)

OFFSET_X = 50.0
OFFSET_Y = 20.0
STD_X = 10.0
STD_Y = 15.0


@functools.partial(jax.jit, static_argnums=(1,))
def generate_asymmetric_multimodal_data(
    center, n, prng_key,
    offset_x=OFFSET_X, offset_y=OFFSET_Y,
    std_x=STD_X, std_y=STD_Y,
):
    """4 modes at center ± [offset_x, offset_y] with anisotropic noise.

    Modes are well-separated in dim 0 (offset_x=50, std_x=10) and partially
    overlapping in dim 1 (offset_y=20, std_y=15).
    """
    key_sign, key_noise = jr.split(prng_key)
    signs = jr.rademacher(key_sign, shape=(n, 2), dtype=center.dtype)
    offsets = jnp.array([offset_x, offset_y])
    noise_std = jnp.array([std_x, std_y])
    return center + offsets * signs + jr.normal(key_noise, shape=(n, 2)) * noise_std


@jax.jit
def asymmetric_multimodal_log_prob(
    x, center,
    offset_x=OFFSET_X, offset_y=OFFSET_Y,
    std_x=STD_X, std_y=STD_Y,
):
    """log p(x) = sum_d log [N(x_d; c_d - delta_d, s_d^2) + N(x_d; c_d + delta_d, s_d^2)] / 2."""
    offsets = jnp.array([offset_x, offset_y])
    stds = jnp.array([std_x, std_y])
    mode_means = center[:, None] + jnp.stack([-offsets, offsets], axis=-1)   # (2, 2)
    log_component = norm.logpdf(x[..., None], mode_means, stds[:, None])     # (..., 2, 2)
    return jnp.sum(logsumexp(log_component, axis=-1) - jnp.log(2.0), axis=-1)
