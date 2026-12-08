import os
import ast
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import matplotlib.pyplot as plt
from tqdm import trange

jax.config.update("jax_enable_x64", True)

from smooth_testing.biflow import Biflow, FlowConfig
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp

from smooth_testing.biflow_learning import TrainConfig, config_parser, configs_from_args, generate_data, output_dir_name

@eqx.filter_jit
@eqx.filter_vmap(in_axes=(None, 0))
def compute_components_batched(model, x):
    z, log_det = model.flow.bijection.inverse_and_log_det(x)
    base_log_prob = model.flow.base_dist.log_prob(z)
    return base_log_prob, log_det


def map_in_chunks(fn, points, chunk_size, desc):
    num_points = points.shape[0]
    padding = -num_points % chunk_size
    padded_points = jnp.concatenate([points, jnp.repeat(points[-1:], padding, axis=0)])
    outputs = [fn(padded_points[i : i + chunk_size]) for i in trange(0, padded_points.shape[0], chunk_size, desc=desc)]
    return jnp.concatenate(outputs)[:num_points]


def evaluate_log_prob(model, points, chunk_size=100000):
    def flow_log_prob(chunk):
        base_log_prob, log_det = compute_components_batched(model, chunk)
        return base_log_prob + log_det

    return map_in_chunks(flow_log_prob, points, chunk_size, "Evaluating flow log-density")


def gaussian_kde_log_prob(samples, points, chunk_size=2000):
    """Gaussian KDE with Scott's rule: kernel covariance = n^(-2/(d+4)) * sample covariance."""
    num_samples, dim = samples.shape
    kernel_cov = jnp.cov(samples.T) * num_samples ** (-2.0 / (dim + 4))
    kernel_chol = jnp.linalg.cholesky(kernel_cov)
    whiten = lambda x: solve_triangular(kernel_chol, x.T, lower=True).T
    whitened_samples = whiten(samples)
    log_normalizer = (
        -0.5 * dim * jnp.log(2.0 * jnp.pi) - jnp.sum(jnp.log(jnp.diag(kernel_chol))) - jnp.log(num_samples)
    )

    @jax.jit
    def kde_log_prob(chunk):
        squared_dist = jnp.sum((whiten(chunk)[:, None, :] - whitened_samples[None, :, :]) ** 2, axis=-1)
        return logsumexp(-0.5 * squared_dist, axis=-1) + log_normalizer

    return map_in_chunks(kde_log_prob, points, chunk_size, "Evaluating data KDE")


def load_configs(output_dir):
    with open(os.path.join(output_dir, "config.txt")) as config_file:
        flow_dict, train_dict = (ast.literal_eval(line) for line in config_file.read().splitlines()[:2])
    return FlowConfig(**flow_dict), TrainConfig(**train_dict)


def grid_mass(density, x_grid, y_grid):
    return float(density.sum() * (x_grid[1] - x_grid[0]) * (y_grid[1] - y_grid[0]))


def plot_random_cuts(
    model,
    X,
    Y,
    Z_prob,
    x_train,
    key,
    output_dir,
    num_cuts=16,
    half_length_fraction=0.20,
    cut_resolution=8000,
):
    """1D slices of the learned density along random lines through training samples.

    Anchors are training points drawn uniformly, so cuts cover each mode in proportion to its mass;
    each cut goes through its anchor along a uniformly random direction. The half length is a
    fraction of the domain extent, measured per axis, so the cut is isotropic in normalised units.
    """
    anchor_key, angle_key = jr.split(key)
    anchors = jr.choice(anchor_key, x_train, (num_cuts,), replace=False)
    angles = jr.uniform(angle_key, (num_cuts,), minval=0.0, maxval=jnp.pi)

    domain_extent = jnp.array([X.max() - X.min(), Y.max() - Y.min()])
    half_extent = half_length_fraction * domain_extent
    directions = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1) * half_extent

    t = jnp.linspace(-1.0, 1.0, cut_resolution)
    cut_points = anchors[:, None, :] + t[None, :, None] * directions[:, None, :]
    cut_density = jnp.exp(evaluate_log_prob(model, cut_points.reshape(-1, 2))).reshape(num_cuts, cut_resolution)

    # d(density)/dt and d²(density)/dt² via central differences; dt = 2 / (cut_resolution - 1)
    dt = 2.0 / (cut_resolution - 1)
    cut_density_deriv = jnp.stack(
        [jnp.gradient(cut_density[i], dt) for i in range(num_cuts)]
    )
    cut_density_deriv2 = jnp.stack(
        [jnp.gradient(cut_density_deriv[i], dt) for i in range(num_cuts)]
    )

    num_cols = int(np.ceil(np.sqrt(num_cuts)))
    num_rows = int(np.ceil(num_cuts / num_cols))
    # each cut panel: 3 stacked rows (p, dp/dt, d²p/dt²); map occupies full left column pair
    fig = plt.figure(figsize=(8 + 4 * num_cols, 5.5 * num_rows))
    outer_grid = fig.add_gridspec(1, num_cols + 2, wspace=0.35)

    ax_map = fig.add_subplot(outer_grid[0, :2])
    ax_map.imshow(
        np.asarray(Z_prob),
        origin="lower",
        extent=(float(X.min()), float(X.max()), float(Y.min()), float(Y.max())),
        aspect="auto",
        cmap="Reds",
    )
    colors = plt.cm.tab10(np.arange(num_cuts) % 10)
    for i in range(num_cuts):
        ax_map.plot(cut_points[i, :, 0], cut_points[i, :, 1], color=colors[i], linewidth=1.2)
        ax_map.annotate(str(i), tuple(np.asarray(cut_points[i, -1])), color=colors[i], fontsize=10, fontweight="bold")
    ax_map.set_xlim(float(X.min()), float(X.max()))
    ax_map.set_ylim(float(Y.min()), float(Y.max()))
    ax_map.set_title("Cut locations")
    ax_map.set_xlabel("Dimension 0")
    ax_map.set_ylabel("Dimension 1")

    right_grid = outer_grid[0, 2:].subgridspec(num_rows, num_cols, hspace=0.3, wspace=0.45)
    for i in range(num_cuts):
        cell = right_grid[i // num_cols, i % num_cols].subgridspec(3, 1, hspace=0.08)
        ax_p  = fig.add_subplot(cell[0])
        ax_d  = fig.add_subplot(cell[1], sharex=ax_p)
        ax_d2 = fig.add_subplot(cell[2], sharex=ax_p)

        ax_p.plot(t, cut_density[i], color=colors[i], linewidth=0.8)
        ax_p.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax_p.set_title(
            f"Cut {i}: ({anchors[i, 0]:.1f}, {anchors[i, 1]:.1f}), "
            f"{np.degrees(angles[i]):.0f}°",
            fontsize=7,
        )
        ax_p.set_ylabel("p", fontsize=7)
        ax_p.tick_params(labelbottom=False, labelsize=6)

        ax_d.plot(t, cut_density_deriv[i], color=colors[i], linewidth=0.8, linestyle="--")
        ax_d.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax_d.axhline(0.0, color="gray", linestyle=":", linewidth=0.6)
        ax_d.set_ylabel("dp/dt", fontsize=7)
        ax_d.tick_params(labelbottom=False, labelsize=6)

        ax_d2.plot(t, cut_density_deriv2[i], color=colors[i], linewidth=0.8, linestyle=":")
        ax_d2.axvline(0.0, color="gray", linestyle=":", linewidth=0.8)
        ax_d2.axhline(0.0, color="gray", linestyle=":", linewidth=0.6)
        ax_d2.set_ylabel("d²p/dt²", fontsize=7)
        ax_d2.set_xlabel("t", fontsize=7)
        ax_d2.tick_params(labelsize=6)

    cuts_path = os.path.join(output_dir, "density_random_cuts.png")
    fig.savefig(cuts_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved random density cuts to '{cuts_path}'.")


def main(flow_config=FlowConfig(), train_config=TrainConfig(), output_dir=None):
    if output_dir is None:
        output_dir = output_dir_name(flow_config, train_config)
    else:
        flow_config, train_config = load_configs(output_dir)
    
    key = jr.PRNGKey(42)
    key, data_key = jr.split(key)
    base_mean = jnp.array([500.0, 150.0])
    num_samples = train_config.num_samples

    x_data = generate_data(data_type=train_config.data_type, base_mean=base_mean, n=num_samples, prng_key=data_key)
    num_train = int(0.9 * num_samples)
    x_train = x_data[:num_train]

    meta_path = os.path.join(output_dir, "biflow_meta.npz")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Metadata not found at {meta_path}. Run biflow_learning.py first.")
    
    meta = np.load(meta_path)
    loc = meta["loc"]
    scale = meta["scale"]

    key, model_key = jr.split(key)
    biflow_model = Biflow(key=model_key, loc=loc, scale=scale, config=flow_config)
    
    model_path = os.path.join(output_dir, "trained_biflow.eqx")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model weights not found at {model_path}. Run biflow_learning.py first.")
    
    biflow_model = eqx.tree_deserialise_leaves(model_path, biflow_model)
    
    print("Generating high-resolution 2D density heatmap for overfitting analysis...")
    
    data_min, data_max = x_train.min(axis=0), x_train.max(axis=0)
    padding = 0.1 * (data_max - data_min)
    (x_min, y_min), (x_max, y_max) = data_min - padding, data_max + padding
    
    resolution = 5000
    kde_grid_stride = 10
    x_grid = jnp.linspace(x_min, x_max, resolution)
    y_grid = jnp.linspace(y_min, y_max, resolution)
    X, Y = jnp.meshgrid(x_grid, y_grid)
    
    grid_points = jnp.stack([X.ravel(), Y.ravel()], axis=-1)
    
    Z_log_prob = evaluate_log_prob(biflow_model, grid_points).reshape(resolution, resolution)
    Z_prob = jnp.exp(Z_log_prob)
    print(f"Flow mass captured by the grid: {grid_mass(Z_prob, x_grid, y_grid):.4f}")

    kde_x_grid, kde_y_grid = x_grid[::kde_grid_stride], y_grid[::kde_grid_stride]
    kde_X, kde_Y = jnp.meshgrid(kde_x_grid, kde_y_grid)
    kde_points = jnp.stack([kde_X.ravel(), kde_Y.ravel()], axis=-1)
    kde_prob = jnp.exp(gaussian_kde_log_prob(x_train, kde_points)).reshape(kde_X.shape)
    print(f"Data KDE mass captured by the grid: {grid_mass(kde_prob, kde_x_grid, kde_y_grid):.4f}")

    vmax = float(max(Z_prob.max(), kde_prob.max()))
    fig, (ax_flow, ax_kde) = plt.subplots(1, 2, figsize=(22, 9), sharex=True, sharey=True, layout="constrained")
    ax_flow.pcolormesh(X, Y, Z_prob, shading="auto", cmap="Reds", vmin=0.0, vmax=vmax)
    pcm = ax_kde.pcolormesh(kde_X, kde_Y, kde_prob, shading="auto", cmap="Reds", vmin=0.0, vmax=vmax)
    fig.colorbar(pcm, ax=[ax_flow, ax_kde], label="Probability density")
    ax_flow.set_title("Learned flow density")
    ax_kde.set_title(f"Gaussian KDE of training data (n={x_train.shape[0]}, Scott bandwidth)")
    for ax in (ax_flow, ax_kde):
        ax.set_xlabel("Dimension 0")
    ax_flow.set_ylabel("Dimension 1")

    heatmap_path = os.path.join(output_dir, "heatmap_density.png")
    fig.savefig(heatmap_path, format="png", dpi=600)
    plt.close(fig)
    
    print(f"Saved density heatmap to '{heatmap_path}'.")

    key, cuts_key = jr.split(key)
    plot_random_cuts(biflow_model, X, Y, Z_prob, x_train, cuts_key, output_dir)

if __name__ == "__main__":
    parser = config_parser("Plot the density of a trained Biflow; see smooth_testing/README.md.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    main(*configs_from_args(args), output_dir=args.output_dir)
