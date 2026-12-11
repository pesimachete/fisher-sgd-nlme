"""
plot_comparison.py
==================
Compare the final learned density of several trained Biflow models side by side,
with the true density as the last panel.  All flow panels share the same grid and
colour scale.

Sliced Wasserstein-1 (SW1) is computed per flow and shown in the panel title.
SW1 is a Monte Carlo estimate over random 1-D projections, parallelised on CPU
via JAX.

Usage (from the repo root):

    python -m smooth_testing.plot_comparison <dir1> <dir2> ... [options]

Options:
    --grid-size     Grid resolution per dimension (default 200).
    --n-sw          Samples for sliced W1 (default 100000).
    --sw-proj       Random 1-D projections for SW1 (default 500).
    --sw-batch      Projections per JIT call — tune for memory (default 50).
    --output        Output path (default: comparison.png).
    --cmap          Colormap for flow panels (default 'Purples').
"""

import ast
import os
import argparse

import numpy as np
import matplotlib.pyplot as plt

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
# Sliced W1 (parallelised over projections via JAX)
# ---------------------------------------------------------------------------

@jax.jit
def _sw1_batch(x, y, directions):
    """Mean W1 over a batch of unit directions (B, d).

    Projects x (N, d) and y (N, d) onto each direction, sorts each projection,
    returns the mean absolute difference — exact W1 on each 1-D projection.
    Fully parallelised over B directions via einsum + sort.
    """
    px = jnp.einsum("bd,nd->bn", directions, x)   # (B, N)
    py = jnp.einsum("bd,nd->bn", directions, y)   # (B, N)
    return jnp.mean(jnp.abs(jnp.sort(px, axis=1) - jnp.sort(py, axis=1)))


def sliced_wasserstein(x, y, n_projections=500, batch_size=50, key=None):
    """Sliced Wasserstein-1 between sample sets x (N, d) and y (M, d).

    Splits n_projections into batches of batch_size; each batch is parallelised
    and JIT-compiled on CPU.  Returns the mean SW1 in the same units as x, y.
    """
    if key is None:
        key = jr.PRNGKey(0)
    x = jnp.array(x)
    y = jnp.array(y)
    d = x.shape[1]

    raw = jr.normal(key, (n_projections, d))
    directions = raw / jnp.linalg.norm(raw, axis=1, keepdims=True)

    n_batches = (n_projections + batch_size - 1) // batch_size
    sw_vals = []
    for i in range(n_batches):
        batch = directions[i * batch_size : (i + 1) * batch_size]
        sw_vals.append(float(_sw1_batch(x, y, batch)))

    return float(np.mean(sw_vals))


# ---------------------------------------------------------------------------
# Grid / density helpers
# ---------------------------------------------------------------------------

def density_on_grid(log_prob_fn, grid_x, grid_y):
    pts = jnp.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
    log_p = jax.vmap(log_prob_fn)(pts)
    return np.array(jnp.exp(log_p)).reshape(grid_x.shape)


def grid_mass(density, xs, ys):
    return float(density.sum()) * (xs[1] - xs[0]) * (ys[1] - ys[0])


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


# ---------------------------------------------------------------------------
# Per-directory loading
# ---------------------------------------------------------------------------

def load_dir(output_dir):
    meta = np.load(os.path.join(output_dir, "biflow_meta.npz"))
    with open(os.path.join(output_dir, "config.txt")) as f:
        lines = [l.strip() for l in f if l.strip()]
    flow_dict  = ast.literal_eval(lines[0])
    train_dict = ast.literal_eval(lines[1])
    flow_dict["transformer"] = tuple(flow_dict["transformer"])
    return FlowConfig(**flow_dict), train_dict, meta


def load_final_model(output_dir, flow_config, meta):
    loc   = jnp.array(meta["loc"])
    scale = jnp.array(meta["scale"])
    skeleton = Biflow(key=jr.PRNGKey(0), loc=loc, scale=scale, config=flow_config)
    model = eqx.tree_deserialise_leaves(
        os.path.join(output_dir, "trained_biflow.eqx"), skeleton
    )
    return set_inference_mode(model, True)


def grid_from_meta(meta, train_dict, grid_size):
    if "x_train_min" in meta and "x_train_max" in meta:
        x_min = meta["x_train_min"]
        x_max = meta["x_train_max"]
    else:
        base_mean   = jnp.array(meta.get("base_mean", np.array([500.0, 150.0])))
        data_type   = train_dict.get("data_type", "half_moon")
        num_samples = train_dict.get("num_samples", 10000)
        x_fb = jnp.array(sample_data(data_type, base_mean, num_samples, jr.PRNGKey(0)))
        x_train_fb = x_fb[:int(0.9 * num_samples)]
        x_min = np.array(x_train_fb.min(axis=0))
        x_max = np.array(x_train_fb.max(axis=0))
    padding = 0.1 * (x_max - x_min)
    xs = np.linspace(x_min[0] - padding[0], x_max[0] + padding[0], grid_size)
    ys = np.linspace(x_min[1] - padding[1], x_max[1] + padding[1], grid_size)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return xs, ys, grid_x, grid_y


# ---------------------------------------------------------------------------
# Title construction
# ---------------------------------------------------------------------------

def regularizer_title(train_dict):
    parts = []
    if train_dict.get("score_weight", 0.0):
        label = "Score (u)" if train_dict.get("standardized_score", False) else "Score (x)"
        parts.append(f"{label} {train_dict['score_weight']:g}")
    if train_dict.get("hess_weight", 0.0):
        parts.append(f"Hessian {train_dict['hess_weight']:g}")
    if train_dict.get("param_weight", 0.0):
        parts.append(f"Param {train_dict['param_weight']:g}")
    if train_dict.get("weight_decay", 0.0):
        parts.append(f"WD {train_dict['weight_decay']:g}")
    return " + ".join(parts) if parts else "NLL only"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def plot_comparison(
    output_dirs,
    grid_size=200,
    n_sw=100000,
    sw_projections=500,
    sw_batch=50,
    output_path="comparison.png",
    cmap="Purples",
):
    n_flows = len(output_dirs)
    ncols   = n_flows + 1

    configs = [load_dir(d) for d in output_dirs]

    data_types = [td.get("data_type", "half_moon") for _, td, _ in configs]
    if len(set(data_types)) > 1:
        raise ValueError(f"Mixed data_types across dirs: {data_types}")
    data_type = data_types[0]

    _, first_td, first_meta = configs[0]
    xs, ys, grid_x, grid_y = grid_from_meta(first_meta, first_td, grid_size)

    base_mean = (
        jnp.array(first_meta["base_mean"]) if "base_mean" in first_meta
        else jnp.array([500.0, 150.0])
    )

    # True samples drawn once, reused across all flows
    print(f"Drawing {n_sw} true samples for SW1 reference...")
    true_sw = np.array(sample_data(data_type, base_mean, n_sw, jr.PRNGKey(99)))

    # Evaluate flows
    print(f"\nEvaluating {n_flows} flows...")
    densities, titles, masses, w1_sliced = [], [], [], []

    for i, (d, (fc, td, meta)) in enumerate(zip(output_dirs, configs)):
        print(f"\n  [{i+1}/{n_flows}] {os.path.basename(d)}")
        model = load_final_model(d, fc, meta)

        # Density on grid
        density = density_on_grid(model.flow.log_prob, grid_x, grid_y)
        densities.append(density)
        titles.append(regularizer_title(td))
        masses.append(grid_mass(density, xs, ys))

        # Sliced W1
        print(f"    Sampling {n_sw} flow samples for SW1...")
        flow_sw = np.array(model.flow.sample(jr.key(i), (n_sw,)))
        print(f"    Computing SW1 ({sw_projections} projections)...")
        sw = sliced_wasserstein(
            flow_sw, true_sw,
            n_projections=sw_projections,
            batch_size=sw_batch,
            key=jr.PRNGKey(i + 100),
        )
        w1_sliced.append(sw)
        print(f"    SW1 = {sw:.4f}")

    vmax = max(d.max() for d in densities)

    # True density on grid
    print("\nEvaluating true density on grid...")
    true_density = density_on_grid(true_log_prob_fn(data_type, base_mean), grid_x, grid_y)
    true_mass = grid_mass(true_density, xs, ys)

    # Figure
    fig, axes = plt.subplots(
        1, ncols,
        figsize=(4.5 * ncols, 5.5),
        sharex=True, sharey=True,
        constrained_layout=True,
    )

    for ax, density, title, mass, sw in zip(
        axes[:-1], densities, titles, masses, w1_sliced
    ):
        pcm = ax.pcolormesh(
            grid_x, grid_y, density,
            shading="auto", cmap=cmap, vmin=0.0, vmax=vmax,
        )
        ax.set_title(
            f"{title}\nmass {mass:.3f} | SW₁={sw:.3f}",
            fontsize=9,
        )
        ax.set_xlabel("dim 0")
    axes[0].set_ylabel("dim 1")

    fig.colorbar(pcm, ax=axes[:-1], label="Density", shrink=0.8)

    ax_true = axes[-1]
    pcm_true = ax_true.pcolormesh(
        grid_x, grid_y, true_density,
        shading="auto", cmap="Greens", vmin=0.0,
    )
    fig.colorbar(pcm_true, ax=ax_true, label="Density", shrink=0.8)
    ax_true.set_title(f"True density\nmass {true_mass:.3f}", fontsize=9)
    ax_true.set_xlabel("dim 0")

    fig.suptitle(
        f"Regularizer comparison — {data_type}"
        f"  (SW₁: N={n_sw}, {sw_projections} projections)",
        fontweight="bold", fontsize=11,
    )

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved to {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("dirs",        nargs="+",  help="biflow_outputs_... directories")
    parser.add_argument("--grid-size", type=int,   default=200)
    parser.add_argument("--n-sw",      type=int,   default=100000, help="Samples for sliced W1")
    parser.add_argument("--sw-proj",   type=int,   default=500,    help="Projections for SW1")
    parser.add_argument("--sw-batch",  type=int,   default=50,     help="Projections per JIT call")
    parser.add_argument("--output",    default="comparison.png")
    parser.add_argument("--cmap",      default="Purples")
    args = parser.parse_args()

    plot_comparison(
        output_dirs=args.dirs,
        grid_size=args.grid_size,
        n_sw=args.n_sw,
        sw_projections=args.sw_proj,
        sw_batch=args.sw_batch,
        output_path=args.output,
        cmap=args.cmap,
    )


if __name__ == "__main__":
    main()
