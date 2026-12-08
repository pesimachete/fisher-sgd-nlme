# smooth_testing

2D normalizing flows (Biflow) built from coupling layers, trained by maximum likelihood with optional
smoothness regularizers. A single command trains any combination of transformer, conditioner and
regularizer. The output folder name is built from that combination.

| File | Contents |
|---|---|
| `transformers.py` | Scalar transformers (`rqs`, `cubic_rational`, `sinh`) and `build_transformer` |
| `regularizers.py` | Score (1st order), finite-difference Hessian (2nd order) and parameter-norm penalties |
| `biflow.py` | Conditioners (`mlp`, `pool_dropout`), `FlowConfig`, `Biflow` |
| `biflow_learning.py` | Data, `TrainConfig`, presets, loss, training loop, command line |
| `overheat.py` | Density heatmap and random 1D cuts of a trained model |
| `half_moon.py` | Half-moon sampler and its exact density (`RADIUS`, `NOISE_STD`) |
| `multimodal.py` | Four-mode Gaussian mixture sampler and its exact density (`MODE_OFFSET`, `COMPONENT_STD`) |
| `legacy/` | Pre-refactor scripts, kept for reference only |

## Running

Run every command from the **repository root**. Output folders are created in the current directory.

```bash
python -m smooth_testing.biflow_learning [PRESET] [--option VALUE ...]
python -m smooth_testing.overheat        [PRESET] [--option VALUE ...] [--output-dir DIR]
```

1. `PRESET` picks a starting configuration. The default is `cubic_rational`.
2. Each `--option` overrides one field of that preset. Options you leave out keep the preset's value.
3. `overheat` takes **the same preset and options** as the training run. It uses them to find the
   folder and rebuild the architecture. Pass `--output-dir` to point it at a folder directly
   (for example one from before this naming scheme). You still need options that reproduce that
   folder's architecture.

`python -m smooth_testing.biflow_learning --help` lists every flag.

### Value syntax

| Kind | Syntax | Example |
|---|---|---|
| number | plain | `--epochs 2000`, `--hess-weight 1e-2` |
| boolean | `true` / `false` | `--spectral-norm true` |
| optional number | number or `none` | `--lipschitz-constant none` |
| list | space-separated, in order | `--transformer cubic_rational cubic_rational sinh` |

A regularizer weight of `0` turns that term off entirely: it is not computed and not in the folder name.

## Presets

| Field | `cubic_rational` | `rqs_sinh` | `rqs_dropout` |
|---|---|---|---|
| `transformer` | `cubic_rational ×3, sinh` | `rqs, sinh` | `rqs` |
| `num_layers` | 4 | 4 | 8 |
| `conditioner` | `mlp` | `mlp` | `pool_dropout` |
| `width` / `depth` | 16 / 2 | 32 / 2 | 16 / 2 |
| `activation` | `gelu` | `gelu` | `relu` |
| `lipschitz_constant` | `none` | 0.5 | n/a |
| `spectral_norm` | n/a | n/a | `false` |
| `rqs_knots` | n/a | 8 | 6 |
| `data_type` | `half_moon` | `multimodal` | `multimodal` |
| `epochs` | 5000 | 5000 | 3000 |
| `batch_size` | 1000 | 500 | 1000 |
| `learning_rate` | 1e-3 | 5e-3 | 5e-3 |
| `weight_decay` | 0 | 1e-4 | 1e-4 |
| `score_weight` | 1e-3 | 0 | 0 |
| `hess_weight` | 1e-3 | 0 | 1e-3 |
| `param_weight` | 1e-3 | 0 | 0 |

Every field not listed takes its default from the option tables below.

## Flow options (`FlowConfig`)

| Flag | Type | Default | Applies to | Meaning |
|---|---|---|---|---|
| `--transformer` | list of `rqs`, `cubic_rational`, `sinh` | `cubic_rational cubic_rational cubic_rational sinh` | all | Scalar transformer of every coupling layer, composed in the order given |
| `--num-layers` | int | 4 | all | Number of coupling layers (each followed by a swap of the two coordinates) |
| `--conditioner` | `mlp`, `pool_dropout` | `mlp` | all | Network that maps the untouched coordinate to the transformer parameters |
| `--width` | int | 16 | all | Hidden width of the conditioner |
| `--depth` | int | 2 | all | Number of hidden layers of the conditioner |
| `--activation` | `gelu`, `silu`, `relu` | `gelu` | all | Hidden activation of the conditioner |
| `--output-scale` | float | 0.1 | `mlp` | Multiplies the conditioner output. The last layer starts at zero, so the flow starts close to the identity |
| `--lipschitz-constant` | float or `none` | `none` | `mlp` | Each layer rescaled as W / max(1, ‖W‖₂ / c). `none` turns the constraint off |
| `--spectral-norm` | bool | `false` | `pool_dropout` | Each layer normalized to ‖W‖₂ = 1, with the norm held constant under differentiation |
| `--dropout-p` | float | 0.1 | `pool_dropout` | Dropout probability |
| `--mask-pool-size` | int | 100 | `pool_dropout` | Number of dropout masks drawn at initialization. Each training step uses one at random, and validation uses none |
| `--rqs-knots` | int | 8 | `rqs` | Number of spline knots |
| `--rqs-interval` | float | 5.0 | `rqs` | The spline acts on [−interval, interval] and is the identity outside it |

### Transformers

| Name | Parameters per coordinate | Smoothness | Formula |
|---|---|---|---|
| `rqs` | 3K + 4 | C¹ | flowjax rational-quadratic spline |
| `cubic_rational` | 3 | C^∞ | h(x) = x + λ(x − γ) / (1 + β(x − γ)²), inverted with Cardano's formula |
| `sinh` | 5 | C^∞ | h(x) = σ arcsinh(e^μ (e^ν sinh((x − γ)/σ) + δ)) + γ |

Repeating a name stacks copies. Stacked `cubic_rational` layers start with centres γ spread evenly over [−1, 1].

## Training options (`TrainConfig`)

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--data-type` | `half_moon`, `multimodal` | `half_moon` | Target distribution (90% train / 10% validation) |
| `--num-samples` | int | 10000 | Total number of samples |
| `--epochs` | int | 5000 | Training epochs |
| `--batch-size` | int | 1000 | Mini-batch size |
| `--learning-rate` | float | 1e-3 | AdamW learning rate |
| `--weight-decay` | float | 0 | AdamW decoupled weight decay. With 0 it is plain Adam |
| `--score-weight` | float | 1e-3 | λ_s, weight of the score penalty |
| `--standardized-score` | bool | `false` | Measure the score in standardized units u = (x − loc)/scale instead of raw x |
| `--hess-weight` | float | 1e-3 | λ_H, weight of the Hessian penalty |
| `--hess-subsample-size` | int | 100 | Batch points used for the Hessian estimate. Must be ≤ `batch_size` |
| `--fd-step` | float | 1e-2 | Finite-difference step ε, in standardized units |
| `--param-weight` | float | 1e-3 | λ_θ, weight of the L² norm of the coupling-layer parameters |

### Loss

```
L(θ) = − mean_x log p_θ(x)
       + λ_s · mean_x ‖s ⊙ ∇_x log p_θ(x)‖²              (s = scale if --standardized-score true, else 1)
       + λ_H · mean_{x ∈ subsample} ‖H_u v‖²,  v ~ N(0, I)  (≈ ‖H_u‖_F², central differences of step ε)
       + ½ λ_θ · ‖θ_coupling‖²
```

H_u is the Hessian of log p in the standardized units u. The validation number shown during training
is the plain NLL, without the penalties.

## Output folder

```
biflow_outputs_n-<num_samples>_<data>_<transformer>_L<num_layers>_<conditioner>_<constraint>_i-<epochs>_lr-<lr>[_wd-<wd>][_score[u]-<λ_s>][_hess-<λ_H>-fd<ε>][_param-<λ_θ>]
```

| Segment | Example | Built from |
|---|---|---|
| samples | `n-10000` | `num_samples` (always first) |
| data | `half-moon` | `data_type` |
| transformer | `crx3-sinh`, `rqs8-sinh` | `transformer` (`cr` = cubic rational, `xN` = N in a row, `rqsK` = K knots) |
| conditioner | `mlp-gelu-w16d2`, `pooldrop-relu-w16d2-p0-1` | `conditioner`, `activation`, `width`, `depth`, `dropout_p` |
| constraint | `lc-none`, `lc-0-5`, `sn-off` | `lipschitz_constant` (mlp) or `spectral_norm` (pool_dropout) |
| training | `i-5000_lr-0-001` | `epochs`, `learning_rate`, then only the nonzero `weight_decay` and regularizers |

Dots become `-`. **Not in the name:** `output_scale`, `rqs_interval`, `mask_pool_size`,
`batch_size`, `hess_subsample_size`. Two runs that differ only in these write to the
same folder, and the later run overwrites the earlier one.

Each folder contains:
- `trained_biflow.eqx`: the weights
- `biflow_meta.npz`: `loc`, `scale`
- `config.txt`: every field of both configs
- the `overheat` plots

## Examples

```bash
# Default: three cubic rationals + sinh on the half moon, all three regularizers
python -m smooth_testing.biflow_learning

# Same flow without the Hessian penalty and with a Lipschitz-1 conditioner
python -m smooth_testing.biflow_learning --hess-weight 0 --lipschitz-constant 1

# Custom transformer stack on the multimodal data, score penalty in standardized units
python -m smooth_testing.biflow_learning --transformer rqs cubic_rational sinh \
    --data-type multimodal --standardized-score true --score-weight 1e-2

# RQS + sinh preset, constraint removed, short run
python -m smooth_testing.biflow_learning rqs_sinh --lipschitz-constant none --epochs 500

# Dropout preset with smooth activation and spectral normalization
python -m smooth_testing.biflow_learning rqs_dropout --activation gelu --spectral-norm true

# Plot a run: repeat exactly the flags used for training
python -m smooth_testing.overheat rqs_sinh --lipschitz-constant none --epochs 500
```

From Python:

```python
from dataclasses import replace
from smooth_testing.biflow_learning import PRESETS, main

flow_config, train_config = PRESETS["cubic_rational"]
main(replace(flow_config, num_layers=6), replace(train_config, hess_weight=1e-2))
```

## Caveats

- **The Hessian penalty needs a continuous score.** With `rqs` (only C¹) or a `relu` conditioner,
  ∇_x log p jumps. The finite-difference estimate then grows like 1/ε and measures those jumps, not
  the curvature. It is a proper estimate of ‖H_u‖_F² only for the smooth transformers
  (`cubic_rational`, `sinh`) with `gelu`/`silu`.
- `--lipschitz-constant` does nothing with `pool_dropout`, and `--spectral-norm` does nothing with
  `mlp`. They are two different constraints and are not interchangeable.
- The final `Affine` (loc/scale) layer is trained along with the rest, but it is left out of the
  parameter-norm penalty.

## Extending

- **New transformer:** add the bijection to `transformers.py`, then a factory in
  `build_transformer` and a short tag in `TRANSFORMER_TAGS`. The `--transformer` option picks it
  up automatically.
- **New preset:** add a `(FlowConfig(...), TrainConfig(...))` entry to `PRESETS` in `biflow_learning.py`.
- **New option:** add a field to `FlowConfig` or `TrainConfig`. The flag is generated
  automatically. If it changes the result, add it to that config's `tag()` as well.
