import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx


def standardized_score(log_prob, x, scale):
    """Score in u = (x - loc) / scale: grad_u log p = scale * grad_x log p, for a batch x."""
    return scale * jax.vmap(jax.grad(log_prob))(x)


def score_sq_norm(score, scale):
    """Mean ||scale * grad_x log p||^2 over a batch of raw scores; scale = 1 keeps raw-x units."""
    return jnp.mean(jnp.sum((scale * score) ** 2, axis=-1))


def hessian_sq_frobenius_fd(log_prob, x, scale, key, subsample_size, fd_step):
    """Estimate mean ||H_u||_F^2 of log_prob in standardized coordinates u = (x - loc) / scale.

    Uses E_v ||H_u v||^2 = ||H_u||_F^2 for v ~ N(0, I), with H_u v from central
    differences of the standardized score (bias O(fd_step^2)), on a random subsample of x.
    Only meaningful when the score is continuous: jumps make the estimate grow like 1 / fd_step.
    """
    subsample_key, direction_key = jr.split(key)
    x_sub = jr.choice(subsample_key, x, (subsample_size,), replace=False)
    v = jr.normal(direction_key, x_sub.shape)
    dx = fd_step * scale * v
    hvp = (standardized_score(log_prob, x_sub + dx, scale) - standardized_score(log_prob, x_sub - dx, scale)) / (
        2.0 * fd_step
    )
    return jnp.mean(jnp.sum(hvp**2, axis=-1))


def param_sq_norm(module):
    return sum(jnp.sum(p**2) for p in jax.tree.leaves(eqx.filter(module, eqx.is_inexact_array)))
