from itertools import groupby

import jax
import jax.numpy as jnp
from jaxtyping import Array

from flowjax.bijections import Chain, RationalQuadraticSpline
from flowjax.bijections.bijection import AbstractBijection

SIGMA_MIN = 1e-1
SHIFT_COMPRESSION = 10.0
ASYMPTOTIC_THRESHOLD = 15.0

LAMBDA_LOW = -1.0 + 1e-3
LAMBDA_HIGH = 8.0 - 1e-3
BETA_MIN = 1e-1
H_PRIME_MIN = 1e-8
CBRT_ARG_MIN = 1e-30


def stable_log_cosh(z):
    abs_z = jnp.abs(z)
    return abs_z + jnp.log1p(jnp.exp(-2.0 * abs_z)) - jnp.log(2.0)


def stable_half_log1p_sq(x):
    is_large = x**2 > 1e8
    x_small = jnp.where(is_large, 0.0, x)
    x_large = jnp.where(is_large, x, 1.0)
    return jnp.where(is_large, jnp.log(jnp.abs(x_large)), 0.5 * jnp.log1p(x_small**2))


class SinhConjugation(AbstractBijection):
    """h(x) = sigma * arcsinh(e^mu (e^nu sinh((x - gamma) / sigma) + delta)) + gamma."""

    theta: Array
    shape: tuple[int, ...] = ()
    cond_shape: None = None

    def __init__(self):
        self.theta = jnp.zeros(5)

    @property
    def gamma(self):
        return self.theta[0]

    @property
    def sigma(self):
        return jax.nn.softplus(self.theta[1]) + SIGMA_MIN

    @property
    def delta(self):
        return self.theta[2]

    @property
    def mu(self):
        return jnp.arcsinh(self.theta[3] / SHIFT_COMPRESSION)

    @property
    def nu(self):
        return jnp.arcsinh(self.theta[4] / SHIFT_COMPRESSION)

    def transform_and_log_det(self, x, condition=None):
        mu, nu, sigma = self.mu, self.nu, self.sigma
        u = (x - self.gamma) / sigma
        is_tail = jnp.abs(u) > ASYMPTOTIC_THRESHOLD
        u_safe = jnp.where(is_tail, 0.0, u)
        arg = jnp.exp(mu) * (jnp.exp(nu) * jnp.sinh(u_safe) + self.delta)
        y_exact = sigma * jnp.arcsinh(arg) + self.gamma
        log_det_exact = mu + nu + stable_log_cosh(u_safe) - stable_half_log1p_sq(arg)
        y_tail = x + jnp.sign(u) * sigma * (mu + nu)
        return jnp.where(is_tail, y_tail, y_exact), jnp.where(is_tail, 0.0, log_det_exact)

    def inverse_and_log_det(self, y, condition=None):
        mu, nu, sigma = self.mu, self.nu, self.sigma
        w = (y - self.gamma) / sigma
        is_tail = jnp.abs(w) > ASYMPTOTIC_THRESHOLD + jnp.abs(mu + nu)
        w_safe = jnp.where(is_tail, 0.0, w)
        x_exact = sigma * jnp.arcsinh(jnp.exp(-nu) * (jnp.exp(-mu) * jnp.sinh(w_safe) - self.delta)) + self.gamma
        x_tail = y - jnp.sign(w) * sigma * (mu + nu)
        x = jnp.where(is_tail, x_tail, x_exact)
        _, log_det = self.transform_and_log_det(x)
        return x, -log_det


class CubicRationalBijection(AbstractBijection):
    """h(x) = x + lambda (x - gamma) / (1 + beta (x - gamma)^2), inverted by Cardano's formula."""

    theta: Array
    shape: tuple[int, ...] = ()
    cond_shape: None = None

    def __init__(self, gamma_init=0.0):
        self.theta = jnp.array([gamma_init, 0.0, 0.0])

    @property
    def gamma(self):
        return self.theta[0]

    @property
    def lambda_(self):
        lambda_range = LAMBDA_HIGH - LAMBDA_LOW
        identity_offset = jax.scipy.special.logit(-LAMBDA_LOW / lambda_range)
        return LAMBDA_LOW + lambda_range * jax.nn.sigmoid(self.theta[1] + identity_offset)

    @property
    def beta_(self):
        return BETA_MIN + jax.nn.softplus(self.theta[2] + 1.0)

    def _log_h_prime(self, z):
        beta_z_sq = self.beta_ * z**2
        h_prime = 1.0 + self.lambda_ * (1.0 - beta_z_sq) / (1.0 + beta_z_sq) ** 2
        return jnp.log(jnp.maximum(h_prime, H_PRIME_MIN))

    def transform_and_log_det(self, x, condition=None):
        z = x - self.gamma
        y = x + self.lambda_ * z / (1.0 + self.beta_ * z**2)
        return y, self._log_h_prime(z)

    def inverse_and_log_det(self, y, condition=None):
        lambda_, beta_ = self.lambda_, self.beta_
        w = y - self.gamma
        a, b, c, d = beta_, -beta_ * w, 1.0 + lambda_, -w
        delta0 = b**2 - 3.0 * a * c
        delta1 = 2.0 * b**3 - 9.0 * a * b * c + 27.0 * a**2 * d
        sqrt_disc = jnp.sqrt(jnp.maximum(delta1**2 - 4.0 * delta0**3, 0.0))
        sign = jnp.where(delta1 >= 0.0, 1.0, -1.0)
        cbrt_arg = 0.5 * (delta1 + sign * sqrt_disc)
        is_degenerate = jnp.abs(cbrt_arg) < CBRT_ARG_MIN
        C_ = jnp.cbrt(jnp.where(is_degenerate, 1.0, cbrt_arg))
        z = jnp.where(
            is_degenerate,
            -b / (3.0 * a),
            -(b + C_ + delta0 / C_) / (3.0 * a),
        )
        return z + self.gamma, -self._log_h_prime(z)


TRANSFORMER_TAGS = {"rqs": "rqs", "cubic_rational": "cr", "sinh": "sinh"}


def build_transformer(names, rqs_knots=8, rqs_interval=5.0):
    """Compose scalar transformers by name; stacked cubic rationals get centres spread over [-1, 1]."""
    num_cubic = names.count("cubic_rational")
    cubic_gammas = iter(jnp.linspace(-1.0, 1.0, num_cubic))
    factories = {
        "rqs": lambda: RationalQuadraticSpline(knots=rqs_knots, interval=rqs_interval),
        "cubic_rational": lambda: CubicRationalBijection(next(cubic_gammas)),
        "sinh": SinhConjugation,
    }
    unknown = set(names) - factories.keys()
    if unknown:
        raise ValueError(f"Unknown transformers {unknown}, expected a subset of {set(factories)}.")
    bijections = [factories[name]() for name in names]
    return bijections[0] if len(bijections) == 1 else Chain(bijections)


def transformer_tag(names, rqs_knots):
    """E.g. ('cubic_rational',)*3 + ('sinh',) -> 'crx3-sinh'; ('rqs', 'sinh') -> 'rqs8-sinh'."""
    parts = []
    for name, group in groupby(names):
        tag = TRANSFORMER_TAGS[name] + (str(rqs_knots) if name == "rqs" else "")
        count = len(list(group))
        parts.append(tag + (f"x{count}" if count > 1 else ""))
    return "-".join(parts)
