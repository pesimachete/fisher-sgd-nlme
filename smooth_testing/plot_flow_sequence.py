"""
plot_flow_sequence.py
=====================
Plot the learned flow density at a sequence of training checkpoints saved by biflow_learning.py.

Usage (from the smooth_testing package root or the repo root):

    python smooth_testing/plot_flow_sequence.py <output_dir> [--num-snapshots N] [--grid-size G]

<output_dir> is the biflow_outputs_... directory produced by biflow_learning.py.
It must contain:
  - checkpoints/biflow_epoch_XXXXX.eqx   (model checkpoints)
  - biflow_meta.npz                       (loc, scale)
  - config.txt                            (flow / train configs, used to rebuild the skeleton)

Outputs are written into <output_dir>/plots/.
"""

import ast
import os
import re
import argparse

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

jax.config.update("jax_enable_x64", True)

from smooth_testing.biflow import Biflow, FlowConfig, set_inference_mode
from smooth_testing.half_moon import half_moon_log_prob, generate_half_moon_data
from smooth_testing.multimodal import multimodal_log_prob, generate_multimodal_data
from smooth_testing.asymmetric_multimodal import asymmetric_multimodal_log_prob, generate_asymmetric_multimodal_data
from smooth_testing.ring import ring_log_prob, generate_ring_data


# ---------------------------------------------------------------------------
# Grid helpers
# ---------------------------------------------------------------------------

def make_grid(x_data, grid_size, margin_frac=0.15):
    """Build a 2-D evaluation grid that covers the data with a margin."""
    x_min, x_max = x_data[:, 0].min(), x_data[:, 0].max()
    y_min, y_max = x_data[:, 1].min(), x_data[:, 1].max()
    x_margin = (x_max - x_min) * margin_frac
    y_margin = (y_max - y_min) * margin_frac
    xs = np.linspace(x_min - x_margin, x_max + x_margin, grid_size)
    ys = np.linspace(y_min - y_margin, y_max + y_margin, grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)                   # (G, G)
    return xs, ys, grid_x, grid_y


def density_on_grid(log_prob_fn, grid_x, grid_y):
    """Evaluate exp(log_prob_fn) on a meshgrid; returns (G, G) density array."""
    pts = jnp.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)   # (G*G, 2)
    log_p = jax.vmap(log_prob_fn)(pts)
    return np.array(jnp.exp(log_p)).reshape(grid_x.shape)


def grid_mass(density, xs, ys):
    """Riemann-sum approximation of the total probability mass on the grid."""
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    return float(density.sum()) * dx * dy


# ---------------------------------------------------------------------------
# Checkpoint loading
# ---------------------------------------------------------------------------

def load_checkpoints(checkpoint_dir, num_snapshots, skeleton):
    """Return (epochs, models) for num_snapshots evenly spaced checkpoints."""
    files = sorted(
        [f for f in os.listdir(checkpoint_dir) if f.endswith(".eqx")],
        key=lambda f: int(re.search(r"\d+", f).group()),
    )
    if not files:
        raise FileNotFoundError(f"No .eqx files found in {checkpoint_dir}")

    indices = np.linspace(0, len(files) - 1, num_snapshots, dtype=int)
    selected = [files[i] for i in indices]
    epochs = [int(re.search(r"\d+", f).group()) for f in selected]
    models = [
        set_inference_mode(
            eqx.tree_deserialise_leaves(os.path.join(checkpoint_dir, f), skeleton),
            True,
        )
        for f in selected
    ]
    return epochs, models


# ---------------------------------------------------------------------------
# True density helpers
# ---------------------------------------------------------------------------

def true_log_prob_fn(data_type, base_mean):
    if data_type == "half_moon":
        return lambda x: half_moon_log_prob(x, base_mean)
    if data_type == "multimodal":
        return lambda x: multimodal_log_prob(x, base_mean)
    if data_type == "asymmetric_multimodal":
        return lambda x: asymmetric_multimodal_log_prob(x, base_mean)
    if data_type == "ring":
        return lambda x: ring_log_prob(x, base_mean)
    raise ValueError(f"Unknown data_type '{data_type}'")


def sample_data(data_type, base_mean, n, key):
    if data_type == "half_moon":
        return generate_half_moon_data(base_mean, n, key)
    if data_type == "multimodal":
        return generate_multimodal_data(base_mean, n, key)
    if data_type == "asymmetric_multimodal":
        return generate_asymmetric_multimodal_data(base_mean, n, key)
    if data_type == "ring":
        return generate_ring_data(base_mean, n, key)
    raise ValueError(f"Unknown data_type '{data_type}'")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_progression(
    output_dir,
    num_snapshots=6,
    grid_size=200,
    n_scatter=2000,
):
    checkpoint_dir = os.path.join(output_dir, "checkpoints")
    meta = np.load(os.path.join(output_dir, "biflow_meta.npz"))
    loc = jnp.array(meta["loc"])
    scale = jnp.array(meta["scale"])

    # Read FlowConfig and TrainConfig from config.txt.
    # biflow_learning.py writes two lines: repr(asdict(flow_config)), repr(asdict(train_config)).
    config_path = os.path.join(output_dir, "config.txt")
    with open(config_path) as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    flow_dict  = ast.literal_eval(lines[0])
    train_dict = ast.literal_eval(lines[1])

    # Reconstruct FlowConfig, converting the transformer list back to a tuple of strings.
    flow_dict["transformer"] = tuple(flow_dict["transformer"])
    flow_config = FlowConfig(**flow_dict)

    data_type = train_dict.get("data_type", "half_moon")

    if "base_mean" in meta and "x_train_min" in meta and "x_train_max" in meta:
        base_mean = jnp.array(meta["base_mean"])
        x_train_min = meta["x_train_min"]
        x_train_max = meta["x_train_max"]
    else:
        # Fallback for old meta files: use the hardcoded generation centre and
        # regenerate a large sample to get reliable data bounds.
        base_mean = jnp.array([500.0, 150.0])
        num_samples = train_dict.get("num_samples", 10000)
        x_fallback = jnp.array(sample_data(data_type, base_mean, num_samples, jr.PRNGKey(0)))
        x_train_fallback = x_fallback[:int(0.9 * num_samples)]
        x_train_min = np.array(x_train_fallback.min(axis=0))
        x_train_max = np.array(x_train_fallback.max(axis=0))

    padding = 0.1 * (x_train_max - x_train_min)
    xs = np.linspace(x_train_min[0] - padding[0], x_train_max[0] + padding[0], grid_size)
    ys = np.linspace(x_train_min[1] - padding[1], x_train_max[1] + padding[1], grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)

    x_scatter = np.array(sample_data(data_type, base_mean, n_scatter, jr.PRNGKey(0)))
    true_lp = true_log_prob_fn(data_type, base_mean)
    true_density = density_on_grid(true_lp, grid_x, grid_y)
    true_mass = grid_mass(true_density, xs, ys)

    # Build model skeleton with the exact same config used during training
    print(f"Rebuilding skeleton: {flow_config}")
    skeleton = Biflow(key=jr.PRNGKey(0), loc=loc, scale=scale, config=flow_config)

    # Load checkpoints
    epochs, models = load_checkpoints(checkpoint_dir, num_snapshots, skeleton)

    # Compute flow densities
    flow_densities = []
    for epoch, model in zip(epochs, models):
        print(f"  Evaluating epoch {epoch}...")
        d = density_on_grid(model.flow.log_prob, grid_x, grid_y)
        flow_densities.append((epoch, d, grid_mass(d, xs, ys)))

    os.makedirs(os.path.join(output_dir, "plots"), exist_ok=True)

    # ------------------------------------------------------------------
    # Figure 1: shared colour scale progression + true density
    # ------------------------------------------------------------------
    ncols = num_snapshots + 1  # flow snapshots + true
    vmax = max(
        max(d.max() for _, d, _ in flow_densities),
        true_density.max(),
    )

    fig, axes = plt.subplots(
        1, ncols,
        figsize=(4.5 * ncols, 4.5),
        sharex=True, sharey=True,
        constrained_layout=True,
    )

    for ax, (epoch, density, mass) in zip(axes[:-1], flow_densities):
        ax.pcolormesh(grid_x, grid_y, density, shading="auto", cmap="Purples", vmin=0.0, vmax=vmax)
        ax.set_title(f"Epoch {epoch}\n(mass {mass:.3f})", fontsize=10)
        ax.set_xlabel("dim 0")
    axes[0].set_ylabel("dim 1")

    pcm = axes[-1].pcolormesh(grid_x, grid_y, true_density, shading="auto", cmap="Greens", vmin=0.0, vmax=vmax)
    axes[-1].set_title(f"True density\n(mass {true_mass:.3f})", fontsize=10)
    axes[-1].set_xlabel("dim 0")
    fig.colorbar(pcm, ax=axes, label="Density", shrink=0.8)
    fig.suptitle(f"Flow training progression — {data_type} — shared scale", fontweight="bold")

    path1 = os.path.join(output_dir, "plots", "flow_progression_shared_scale.png")
    fig.savefig(path1, dpi=150)
    plt.close(fig)
    print(f"Saved {path1}")

    # ------------------------------------------------------------------
    # Figure 2: per-panel scale (shows fine structure at each stage)
    # ------------------------------------------------------------------
    fig2, axes2 = plt.subplots(
        1, ncols,
        figsize=(4.5 * ncols, 4.5),
        sharex=True, sharey=True,
        constrained_layout=True,
    )
    for ax, (epoch, density, mass) in zip(axes2[:-1], flow_densities):
        pcm2 = ax.pcolormesh(grid_x, grid_y, density, shading="auto", cmap="Purples", vmin=0.0)
        ax.set_title(f"Epoch {epoch}\n(mass {mass:.3f})", fontsize=10)
        ax.set_xlabel("dim 0")
        fig2.colorbar(pcm2, ax=ax, shrink=0.8)
    axes2[0].set_ylabel("dim 1")

    pcm2t = axes2[-1].pcolormesh(grid_x, grid_y, true_density, shading="auto", cmap="Greens", vmin=0.0)
    axes2[-1].set_title(f"True density\n(mass {true_mass:.3f})", fontsize=10)
    axes2[-1].set_xlabel("dim 0")
    fig2.colorbar(pcm2t, ax=axes2[-1], shrink=0.8)
    fig2.suptitle(f"Flow training progression — {data_type} — per-panel scale", fontweight="bold")

    path2 = os.path.join(output_dir, "plots", "flow_progression_per_panel_scale.png")
    fig2.savefig(path2, dpi=150)
    plt.close(fig2)
    print(f"Saved {path2}")

    # ------------------------------------------------------------------
    # Figure 3: final flow vs true, with data scatter overlay
    # ------------------------------------------------------------------
    final_epoch, final_density, final_mass = flow_densities[-1]
    vmax3 = max(final_density.max(), true_density.max())

    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True, constrained_layout=True)
    for ax, density, title, cmap in (
        (axes3[0], true_density, f"True density (mass {true_mass:.3f})", "Greens"),
        (axes3[1], final_density, f"Flow epoch {final_epoch} (mass {final_mass:.3f})", "Purples"),
    ):
        ax.pcolormesh(grid_x, grid_y, density, shading="auto", cmap=cmap, vmin=0.0, vmax=vmax3)
        ax.scatter(x_scatter[:, 0], x_scatter[:, 1], s=1, alpha=0.15, color="black", label="data")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("dim 0")
    axes3[0].set_ylabel("dim 1")
    fig3.suptitle("Final flow vs true density", fontweight="bold")

    path3 = os.path.join(output_dir, "plots", "flow_final_vs_true.png")
    fig3.savefig(path3, dpi=150)
    plt.close(fig3)
    print(f"Saved {path3}")

    # ------------------------------------------------------------------
    # Figure 4: marginals (1-D projections) for each snapshot + true
    # ------------------------------------------------------------------
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]

    fig4, axes4 = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, num_snapshots))

    for (epoch, density, _), c in zip(flow_densities, colors):
        marg_x = density.sum(axis=0) * dy   # integrate over y → marginal in x
        marg_y = density.sum(axis=1) * dx   # integrate over x → marginal in y
        axes4[0].plot(xs, marg_x, color=c, label=f"epoch {epoch}", linewidth=1.2)
        axes4[1].plot(ys, marg_y, color=c, label=f"epoch {epoch}", linewidth=1.2)

    true_marg_x = true_density.sum(axis=0) * dy
    true_marg_y = true_density.sum(axis=1) * dx
    axes4[0].plot(xs, true_marg_x, "k--", linewidth=2, label="true")
    axes4[1].plot(ys, true_marg_y, "k--", linewidth=2, label="true")

    axes4[0].set_xlabel("dim 0")
    axes4[0].set_ylabel("marginal density")
    axes4[0].set_title("Marginal — dim 0")
    axes4[0].legend(fontsize=8, ncol=2)
    axes4[1].set_xlabel("dim 1")
    axes4[1].set_ylabel("marginal density")
    axes4[1].set_title("Marginal — dim 1")
    axes4[1].legend(fontsize=8, ncol=2)

    path4 = os.path.join(output_dir, "plots", "flow_marginals_progression.png")
    fig4.savefig(path4, dpi=150)
    plt.close(fig4)
    print(f"Saved {path4}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output_dir", help="biflow_outputs_... directory from biflow_learning.py")
    parser.add_argument("--num-snapshots", type=int, default=6, help="Number of checkpoints to plot (default 6)")
    parser.add_argument("--grid-size", type=int, default=200, help="Grid resolution per dimension (default 200)")
    parser.add_argument("--n-scatter", type=int, default=2000, help="Data points overlaid on figure 3 (default 2000)")
    args = parser.parse_args()

    print(f"Plotting flow sequence from: {args.output_dir}")
    plot_progression(
        output_dir=args.output_dir,
        num_snapshots=args.num_snapshots,
        grid_size=args.grid_size,
        n_scatter=args.n_scatter,
    )
    print("Done.")


if __name__ == "__main__":
    main()
