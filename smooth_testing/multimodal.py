import functools

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.special import logsumexp
from jax.scipy.stats import norm

jax.config.update("jax_enable_x64", True)

MODE_OFFSET = 50.0
COMPONENT_STD = 10.0


@functools.partial(jax.jit, static_argnums=(1,))
def generate_multimodal_data(center, n, prng_key, mode_offset=MODE_OFFSET, component_std=COMPONENT_STD):
    key_sign, key_noise = jr.split(prng_key)
    signs = jr.rademacher(key_sign, shape=(n, 2), dtype=center.dtype)
    return center + mode_offset * signs + jr.normal(key_noise, shape=(n, 2)) * component_std


@jax.jit
def multimodal_log_prob(x, center, mode_offset=MODE_OFFSET, component_std=COMPONENT_STD):
    """log p(x) = sum_d log [N(x_d; c_d - delta, s^2) + N(x_d; c_d + delta, s^2)] / 2."""
    mode_means = center[:, None] + jnp.array([-mode_offset, mode_offset])
    log_component = norm.logpdf(x[..., None], mode_means, component_std)
    return jnp.sum(logsumexp(log_component, axis=-1) - jnp.log(2.0), axis=-1)
