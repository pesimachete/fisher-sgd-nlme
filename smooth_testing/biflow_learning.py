import os
import argparse
from dataclasses import dataclass, asdict, fields, replace

import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import jax.random as jr
jax.config.update("jax_enable_x64", True)

import equinox as eqx
import optax
from tqdm import trange

from smooth_testing.biflow import ACTIVATIONS, Biflow, FlowConfig, set_active_mask, set_inference_mode
from smooth_testing.transformers import TRANSFORMER_TAGS
from smooth_testing.half_moon import generate_half_moon_data
from smooth_testing.multimodal import generate_multimodal_data
from smooth_testing.asymmetric_multimodal import generate_asymmetric_multimodal_data
from smooth_testing.ring import generate_ring_data
from smooth_testing.regularizers import score_sq_norm, hessian_trace_hutchinson, param_sq_norm


def generate_data(data_type, base_mean, n, prng_key):
    if data_type == "multimodal":
        return generate_multimodal_data(base_mean, n, prng_key)
    if data_type == "half_moon":
        return generate_half_moon_data(base_mean, n, prng_key)
    if data_type == "asymmetric_multimodal":
        return generate_asymmetric_multimodal_data(base_mean, n, prng_key)
    if data_type == "ring":
        return generate_ring_data(base_mean, n, prng_key)
    raise ValueError(f"Unknown data_type '{data_type}'.")


@dataclass(frozen=True)
class TrainConfig:
    data_type: str = "half_moon"
    num_samples: int = 10000
    epochs: int = 2000
    batch_size: int = 1000
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    score_weight: float = 1e-3
    standardized_score: bool = False
    hess_weight: float = 1e-3
    hess_subsample_size: int = 100
    param_weight: float = 1e-3
    checkpoint_every: int = 500  # save model every N epochs; 0 to disable

    def tag(self):
        regularizers = [
            f"score{'u' if self.standardized_score else ''}-{self.score_weight:g}" if self.score_weight else "",
            f"hess-{self.hess_weight:g}" if self.hess_weight else "",
            f"param-{self.param_weight:g}" if self.param_weight else "",
        ]
        parts = [
            f"i-{self.epochs}",
            f"lr-{self.learning_rate:g}",
            f"wd-{self.weight_decay:g}" if self.weight_decay else "",
            *regularizers,
        ]
        return "_".join(part for part in parts if part).replace(".", "-")


PRESETS = {
    "cubic_rational": (FlowConfig(), TrainConfig()),
    "rqs_sinh": (
        FlowConfig(transformer=("rqs", "sinh"), width=32, lipschitz_constant=0.5),
        TrainConfig(
            data_type="multimodal", batch_size=500, learning_rate=5e-3, weight_decay=1e-4,
            score_weight=0.0, hess_weight=0.0, param_weight=0.0,
        ),
    ),
    "rqs_dropout": (
        FlowConfig(
            transformer=("rqs",), num_layers=8, conditioner="pool_dropout", activation="relu", rqs_knots=6,
        ),
        TrainConfig(
            data_type="multimodal", epochs=3000, learning_rate=5e-3, weight_decay=1e-4,
            score_weight=0.0, param_weight=0.0,
        ),
    ),
}


ARG_TYPES = {
    bool: lambda text: {"true": True, "false": False}[text.lower()],
    float | None: lambda text: None if text.lower() == "none" else float(text),
    tuple[str, ...]: str,
}
ARG_CHOICES = {
    "transformer": list(TRANSFORMER_TAGS),
    "conditioner": ["mlp", "pool_dropout"],
    "activation": list(ACTIVATIONS),
    "data_type": ["half_moon", "multimodal", "asymmetric_multimodal", "ring"],
}


def config_parser(description):
    """One --flag per FlowConfig / TrainConfig field; flags left out keep the preset's value."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("preset", nargs="?", default="cubic_rational", choices=list(PRESETS))
    for config_cls in (FlowConfig, TrainConfig):
        group = parser.add_argument_group(config_cls.__name__)
        for field in fields(config_cls):
            group.add_argument(
                f"--{field.name.replace('_', '-')}",
                dest=field.name,
                default=argparse.SUPPRESS,
                type=ARG_TYPES.get(field.type, field.type),
                nargs="+" if field.type == tuple[str, ...] else None,
                choices=ARG_CHOICES.get(field.name),
            )
    return parser


def configs_from_args(args):
    given = vars(args)
    overrides = lambda config_cls: {f.name: given[f.name] for f in fields(config_cls) if f.name in given}
    flow_config, train_config = PRESETS[args.preset]
    flow_overrides = overrides(FlowConfig)
    if "transformer" in flow_overrides:
        flow_overrides["transformer"] = tuple(flow_overrides["transformer"])
    return replace(flow_config, **flow_overrides), replace(train_config, **overrides(TrainConfig))


def output_dir_name(flow_config, train_config):
    data_tag = train_config.data_type.replace("_", "-")
    return f"biflow_outputs_n-{train_config.num_samples}_{data_tag}_{flow_config.tag()}_{train_config.tag()}"


def make_loss(train_config, scale):
    score_scale = scale if train_config.standardized_score else jnp.ones_like(scale)

    def loss_fn(model, x, key):
        log_prob = model.flow.log_prob
        if train_config.score_weight:
            log_p, score = jax.vmap(jax.value_and_grad(log_prob))(x)
        else:
            log_p = jax.vmap(log_prob)(x)
        loss = -jnp.mean(log_p)
        if train_config.score_weight:
            loss += train_config.score_weight * score_sq_norm(score, score_scale)
        if train_config.hess_weight:
            loss += train_config.hess_weight * hessian_trace_hutchinson(
                log_prob, x, scale, key, train_config.hess_subsample_size
            )
        if train_config.param_weight:
            loss += 0.5 * train_config.param_weight * param_sq_norm(model.coupling_layers)
        return loss

    return loss_fn


def plot_loss_curves(train_losses, val_losses, output_dir):
    epochs = np.arange(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, train_losses, label="Train NLL", linewidth=1.2)
    ax.plot(epochs, val_losses, label="Val NLL", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("NLL")
    ax.set_title("Training and validation NLL")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(output_dir, "loss_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(flow_config=FlowConfig(), train_config=TrainConfig()):
    output_dir = output_dir_name(flow_config, train_config)
    os.makedirs(output_dir, exist_ok=True)

    # Subdirectory for model checkpoints
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    if train_config.checkpoint_every:
        os.makedirs(checkpoint_dir, exist_ok=True)

    key = jr.PRNGKey(42)
    key, data_key = jr.split(key)

    base_mean = jnp.array([500.0, 150.0])
    x_data = generate_data(train_config.data_type, base_mean, train_config.num_samples, data_key)

    num_train = int(0.9 * train_config.num_samples)
    x_train = x_data[:num_train]
    x_val = x_data[num_train:]

    loc = jnp.mean(x_train, axis=0)
    scale = jnp.std(x_train, axis=0)

    key, model_key = jr.split(key)
    biflow_model = Biflow(key=model_key, loc=loc, scale=scale, config=flow_config)

    # Weight decay must not apply to the Affine layer's loc and scale — these are
    # fixed data-standardization statistics (mean and std of x_train), not learned
    # parameters.  Their L2 norm is O(500) vs O(1) for MLP weights, so even a small
    # weight_decay would pull them aggressively toward zero and break standardization.
    #
    # We build a boolean mask over the parameter pytree: True = apply weight decay,
    # False = plain Adam only.  The Affine layer is always the last bijection.
    affine = biflow_model.flow.bijection.bijections[-1]
    all_params = eqx.filter(biflow_model, eqx.is_inexact_array)
    wd_mask = jax.tree_util.tree_map(
        lambda x: x is not affine.loc and x is not affine.scale,
        all_params,
    )
    optim = optax.chain(
        optax.masked(optax.add_decayed_weights(train_config.weight_decay), wd_mask),
        optax.adam(train_config.learning_rate),
    )
    opt_state = optim.init(all_params)
    loss_fn = make_loss(train_config, scale)

    @eqx.filter_jit
    def train_step(model, state, x, key):
        mask_key, loss_key = jr.split(key)
        mask_idx = jr.randint(mask_key, (), 0, flow_config.mask_pool_size)
        model = set_active_mask(set_inference_mode(model, False), mask_idx)
        params = eqx.filter(model, eqx.is_inexact_array)
        loss, grads = eqx.filter_value_and_grad(loss_fn)(model, x, loss_key)
        updates, new_state = optim.update(grads, state, params)
        model = eqx.apply_updates(model, updates)
        return model, new_state, loss

    @eqx.filter_jit
    def val_nll(model, x):
        return -jnp.mean(set_inference_mode(model, True).flow.log_prob(x))

    num_batches = num_train // train_config.batch_size
    train_losses = []
    val_losses = []

    pbar = trange(train_config.epochs, desc=f"Training {flow_config.tag()}")
    for epoch in pbar:
        key, perm_key = jr.split(key)
        indices = jr.permutation(perm_key, num_train)

        epoch_train_loss = 0.0
        for i in range(num_batches):
            key, step_key = jr.split(key)
            batch_indices = indices[i * train_config.batch_size : (i + 1) * train_config.batch_size]
            biflow_model, opt_state, loss = train_step(biflow_model, opt_state, x_train[batch_indices], step_key)
            epoch_train_loss += loss

        epoch_train_nll = float(epoch_train_loss / num_batches)
        epoch_val_nll = float(val_nll(biflow_model, x_val))
        train_losses.append(epoch_train_nll)
        val_losses.append(epoch_val_nll)

        pbar.set_postfix(loss=f"{epoch_train_nll:.3f}", val_nll=f"{epoch_val_nll:.3f}")

        # Checkpoint
        if train_config.checkpoint_every and (epoch + 1) % train_config.checkpoint_every == 0:
            ckpt_path = os.path.join(checkpoint_dir, f"biflow_epoch_{epoch + 1:05d}.eqx")
            eqx.tree_serialise_leaves(ckpt_path, biflow_model)

    # Save final model
    model_path = os.path.join(output_dir, "trained_biflow.eqx")
    eqx.tree_serialise_leaves(model_path, biflow_model)
    np.savez(
        os.path.join(output_dir, "biflow_meta.npz"),
        loc=np.array(loc),
        scale=np.array(scale),
        base_mean=np.array(base_mean),
        x_train_min=np.array(x_train.min(axis=0)),
        x_train_max=np.array(x_train.max(axis=0)),
    )

    # Save loss arrays
    np.savez(
        os.path.join(output_dir, "loss_history.npz"),
        train_nll=np.array(train_losses),
        val_nll=np.array(val_losses),
    )

    # Plot loss curves
    loss_plot_path = plot_loss_curves(train_losses, val_losses, output_dir)

    with open(os.path.join(output_dir, "config.txt"), "w") as config_file:
        config_file.write(f"{asdict(flow_config)}\n{asdict(train_config)}\n")

    print(f"\nSaved trained model to {model_path}")
    print(f"Loss curves saved to {loss_plot_path}")
    if train_config.checkpoint_every:
        print(f"Checkpoints saved to {checkpoint_dir}/")


if __name__ == "__main__":
    main(*configs_from_args(config_parser("Train a Biflow; see smooth_testing/README.md.").parse_args()))
