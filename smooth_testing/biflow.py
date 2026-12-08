from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from flowjax.distributions import StandardNormal, Transformed
from flowjax.bijections import Coupling, Chain, Permute, Affine

from smooth_testing.transformers import build_transformer, transformer_tag

ACTIVATIONS = {"gelu": jax.nn.gelu, "silu": jax.nn.silu, "relu": jax.nn.relu}


class LipschitzLinear(eqx.Module):
    """Linear layer rescaled as W / max(1, ||W||_2 / c), so that its spectral norm is at most c."""

    linear: eqx.nn.Linear
    lipschitz_constant: float = eqx.field(static=True)

    def __init__(self, linear, lipschitz_constant):
        self.linear = linear
        self.lipschitz_constant = lipschitz_constant

    def __call__(self, x):
        spectral_norm = jnp.linalg.norm(self.linear.weight, ord=2)
        rescaling = jnp.maximum(1.0, spectral_norm / self.lipschitz_constant)
        return self.linear.weight @ x / rescaling + self.linear.bias


class SpectralNormLinear(eqx.Module):
    """Linear layer W / ||W||_2 with the norm held constant under differentiation."""

    linear: eqx.nn.Linear

    def __init__(self, in_dim, out_dim, key):
        self.linear = eqx.nn.Linear(in_dim, out_dim, key=key)

    def __call__(self, x):
        spectral_norm = jnp.maximum(jax.lax.stop_gradient(jnp.linalg.norm(self.linear.weight, ord=2)), 1e-12)
        return eqx.tree_at(lambda l: l.weight, self.linear, self.linear.weight / spectral_norm)(x)


class ConditionerMLP(eqx.Module):
    layers: list
    activation: Callable = eqx.field(static=True)
    output_scale: float = eqx.field(static=True)

    def __init__(
        self,
        in_size,
        out_size,
        width,
        depth,
        key,
        activation=jax.nn.silu,
        output_scale=1.0,
        lipschitz_constant=None,
    ):
        self.activation = activation
        self.output_scale = output_scale
        self.layers = []
        for i in range(depth + 1):
            key, layer_key = jr.split(key)
            is_first = i == 0
            is_last = i == depth
            in_dim = in_size if is_first else width
            out_dim = out_size if is_last else width

            layer = eqx.nn.Linear(in_dim, out_dim, key=layer_key)
            if is_last:
                layer = eqx.tree_at(lambda l: l.weight, layer, jnp.zeros_like(layer.weight))
                if layer.bias is not None:
                    layer = eqx.tree_at(lambda l: l.bias, layer, jnp.zeros_like(layer.bias))
            if lipschitz_constant is not None:
                layer = LipschitzLinear(layer, lipschitz_constant)

            self.layers.append(layer)

    def __call__(self, x):
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.output_scale * self.layers[-1](x)


class PoolDropoutMLP(eqx.Module):
    """MLP with dropout masks drawn once into a fixed pool; `active_idx` selects the mask in use."""

    layers: list
    mask_pools: list
    p: float
    pool_size: int
    active_idx: int
    inference: bool
    activation: Callable = eqx.field(static=True)

    def __init__(self, in_size, out_size, width, depth, p, pool_size, key, activation=jax.nn.relu, spectral_norm=False):
        self.p = p
        self.pool_size = pool_size
        self.active_idx = 0
        self.inference = False
        self.activation = activation
        self.layers = []
        self.mask_pools = []
        linear_cls = SpectralNormLinear if spectral_norm else eqx.nn.Linear

        for i in range(depth + 1):
            key, layer_key, mask_key = jr.split(key, 3)
            is_first = i == 0
            is_last = i == depth
            in_dim = in_size if is_first else width
            out_dim = out_size if is_last else width

            self.layers.append(linear_cls(in_dim, out_dim, key=layer_key))
            if not is_last:
                self.mask_pools.append(jr.bernoulli(mask_key, 1.0 - p, (pool_size, width)))

    def __call__(self, x):
        for layer, mask_pool in zip(self.layers[:-1], self.mask_pools):
            x = self.activation(layer(x))
            if not self.inference:
                x = x * jnp.where(mask_pool[self.active_idx], 1.0 / (1.0 - self.p), 0.0)
        return self.layers[-1](x)


def _map_pool_dropout(model, update):
    is_pool = lambda node: isinstance(node, PoolDropoutMLP)
    return jax.tree_util.tree_map(lambda node: update(node) if is_pool(node) else node, model, is_leaf=is_pool)


def set_active_mask(model, mask_idx):
    return _map_pool_dropout(model, lambda node: eqx.tree_at(lambda m: m.active_idx, node, mask_idx))


def set_inference_mode(model, inference):
    return _map_pool_dropout(model, lambda node: eqx.tree_at(lambda m: m.inference, node, inference))


@dataclass(frozen=True)
class FlowConfig:
    transformer: tuple[str, ...] = ("cubic_rational",) * 3 + ("sinh",)
    num_layers: int = 4
    conditioner: str = "mlp"
    width: int = 16
    depth: int = 2
    activation: str = "gelu"
    output_scale: float = 0.1
    lipschitz_constant: float | None = None
    spectral_norm: bool = False
    dropout_p: float = 0.1
    mask_pool_size: int = 100
    rqs_knots: int = 8
    rqs_interval: float = 5.0

    def tag(self):
        if self.conditioner == "mlp":
            constraint = f"lc-{self.lipschitz_constant}" if self.lipschitz_constant is not None else "lc-none"
            conditioner = f"mlp-{self.activation}-w{self.width}d{self.depth}"
        else:
            constraint = f"sn-{'on' if self.spectral_norm else 'off'}"
            conditioner = f"pooldrop-{self.activation}-w{self.width}d{self.depth}-p{self.dropout_p}"
        parts = [transformer_tag(self.transformer, self.rqs_knots), f"L{self.num_layers}", conditioner, constraint]
        return "_".join(parts).replace(".", "-")


def build_conditioner(config, out_size, key):
    activation = ACTIVATIONS[config.activation]
    if config.conditioner == "mlp":
        return ConditionerMLP(
            in_size=1,
            out_size=out_size,
            width=config.width,
            depth=config.depth,
            key=key,
            activation=activation,
            output_scale=config.output_scale,
            lipschitz_constant=config.lipschitz_constant,
        )
    if config.conditioner == "pool_dropout":
        return PoolDropoutMLP(
            in_size=1,
            out_size=out_size,
            width=config.width,
            depth=config.depth,
            p=config.dropout_p,
            pool_size=config.mask_pool_size,
            key=key,
            activation=activation,
            spectral_norm=config.spectral_norm,
        )
    raise ValueError(f"Unknown conditioner '{config.conditioner}', expected 'mlp' or 'pool_dropout'.")


class Biflow(eqx.Module):
    flow: Transformed

    def __init__(self, key, loc, scale, config: FlowConfig = FlowConfig()) -> None:
        transformer = build_transformer(config.transformer, config.rqs_knots, config.rqs_interval)
        layers = []

        for _ in range(config.num_layers):
            key, coupling_key, conditioner_key = jr.split(key, 3)
            coupling = Coupling(
                key=coupling_key,
                transformer=transformer,
                untransformed_dim=1,
                dim=2,
                nn_width=config.width,
                nn_depth=config.depth,
            )
            conditioner = build_conditioner(config, coupling.conditioner.layers[-1].out_features, conditioner_key)
            layers.append(eqx.tree_at(lambda c: c.conditioner, coupling, conditioner))
            layers.append(Permute(jnp.roll(jnp.arange(2), shift=1)))

        layers.append(Affine(loc=loc, scale=scale))
        self.flow = Transformed(StandardNormal((2,)), Chain(layers))

    @property
    def coupling_layers(self):
        return self.flow.bijection.bijections[:-1]
