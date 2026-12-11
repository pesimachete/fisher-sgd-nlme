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


def _vT_H_v(log_prob, x, v):
    """Exact v^T H_x v for a single point x and direction v, via reverse-over-reverse AD.

    Computes the directional derivative of the score s(x) = grad_x log_prob(x) in direction v,
    which equals v^T H_x log_prob(x) v.  No finite-difference step, no truncation error.
    """
    score_fn = jax.grad(log_prob)
    # grad of (v . s(x)) w.r.t. x, then dot with v: gives v^T H x v as a scalar.
    return jnp.dot(v, jax.grad(lambda x_: jnp.dot(v, score_fn(x_)))(x))


def hessian_trace_hutchinson(log_prob, x, scale, key, subsample_size):
    """Estimate mean tr(H_u log_prob) in standardized coordinates u = (x - loc) / scale.

    Uses the Hutchinson estimator E_v[v^T H_u v] = tr(H_u) for v ~ N(0, I), computed
    exactly via reverse-over-reverse AD (no finite-difference step or truncation error).
    Matches the sliced score matching objective (Song et al., 2020).

    tr(H_u log_prob) = sum_i d^2 log_prob / du_i^2.

    In score matching this term naturally appears as the Fisher divergence regularizer:
    penalizing it pushes the learned density to have a smoother log-probability surface.
    """
    subsample_key, direction_key = jr.split(key)
    x_sub = jr.choice(subsample_key, x, (subsample_size,), replace=False)

    v_u = jr.normal(direction_key, x_sub.shape)  # (subsample_size, d), directions in u-space

    v_x = scale * v_u  # direction in x-space corresponding to v_u in u-space

    vT_Hv = jax.vmap(lambda xi, vi: _vT_H_v(log_prob, xi, vi))(x_sub, v_x)
    
    return jnp.mean(vT_Hv ** 2)


def param_sq_norm(module):
    return sum(jnp.sum(p**2) for p in jax.tree.leaves(eqx.filter(module, eqx.is_inexact_array)))
