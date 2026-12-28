# Uni-MIMO

MATLAB code for the paper

N.-H. Truong, S. N. Truong, T. Huynh-The, "A Unified Deep Learning Framework for
Reconfigurable MIMO Channel Estimation with Low Parameter and FLOP Cost,"
manuscript under review at Wireless Networks (Springer Nature).

Repository: https://github.com/hatnhcmute/UniMIMO

Uni-MIMO is a channel estimator for MIMO-OFDM in which one network (49,288
parameters, 0.585 GFLOPs) serves the antenna configurations 2x2 to 8x8. The LS
estimates of all antenna pairs are zero-padded to 128 channels, and the network
learns a correction to the interpolated LS estimate.

## Requirements

- MATLAB R2023a
- 5G Toolbox, Deep Learning Toolbox, Image Processing Toolbox
- Parallel Computing Toolbox (optional, GPU training)
- About 12 GB of disk for Dataset_v2 and 2 GB for the additional test sets
- 48 GB RAM for in-memory training, or 16 GB with the LowRAM option

## Usage

A short test run (a few minutes):

```matlab
reproduce('quick')
```

All datasets, models and tables:

```matlab
reproduce('full')
```

All output is written to the folder that contains `reproduce.m`. Finished steps
are skipped, so an interrupted run can be restarted with the same command. The
console output is saved to `reproduce_log_<date>.txt`.

Options:

| Option | Meaning |
|---|---|
| `'Stages'` | subset of `{'data','baseline','revision'}` |
| `'Seeds'` | training seeds of the revision stage, default `43:46` |
| `'Groups'` | model groups of the revision stage, e.g. `'A,F'` |
| `'LowRAM'` | `true` reads the training samples from disk (groups A and F only) |
| `'Train'` | `false` only evaluates existing checkpoints |

## Pipeline

| Stage | Script | Output |
|---|---|---|
| data | `src/baseline/MIMO_code_dataset_v2.m` | `Dataset_v2/`: 9 configurations x 500 realizations, TDL-A to TDL-E, SNR -20 to 20 dB, fd 10 to 310 Hz; 2x8 TDL-C test set per SNR |
| data | `src/revision/MIMO_dataset_v3.m` | `Dataset_v3/`: 6 unseen configurations, Doppler sweep 10 to 1200 Hz, 2x8 at -20 and -15 dB |
| baseline | `src/baseline/MIMO_train_eval_v2.m`, `MIMO_eval_v2.m` | `Results_v2/`: all models with seed 42 |
| revision | `src/revision/MIMO_train_v3.m` | `Results_v3/checkpoints/`: seeds 43 to 46 and control models |
| revision | `src/revision/MIMO_eval_v3.m` | `Results_v3/T01` to `T16` |
| revision | `src/revision/MIMO_dsmismatch.m` | `Dataset_v4/` (delay spread 100, 300, 1000 ns) and `Results_v3/T17`, `T18` |
| revision | `tools/make_figures.m` | `Results_v3/figures/`: Figs. 2 to 7 of the paper, drawn from the tables |

Model groups of the revision stage:

| Group | Models |
|---|---|
| A | Uni-MIMO, UNet, UNet-Res, initial design, ablations, Channelformer, HELENA (seeds 43 to 46) |
| B | nine dedicated models, equal width and equal parameter count |
| C | configuration encoding |
| D | balanced training set, seed 42 |
| E | unnormalized loss |
| F | balanced training set, seeds 43 to 46 |

The groups are independent and can be trained on different computers. On a
CPU computer with 48 GB RAM:

```matlab
reproduce('full', 'Groups', 'B,C,D,E')
```

On a GPU computer with 16 GB RAM:

```matlab
reproduce('full', 'Groups', 'A,F', 'LowRAM', true)
```

Then copy `Results_v3/checkpoints` from the second computer to the first and run:

```matlab
reproduce('full', 'Stages', {'revision'}, 'Train', false)
```

Latency should be measured on one computer only (the paper uses an Intel Core
i5-10500 CPU).

## Data and seeds

- Dataset generation: `rng(42)`; additional test sets: `rng(2027)`, `rng(3031)` to `rng(3034)`.
- Every realization has its own channel seed and noise seed.
- Split: samples with SNR >= -10 dB, 80/10/10 within each configuration, 2782/348/347 in total, `rng(42)`.
- Table T16 checks that no channel seed of a test set occurs in the training set.

The datasets are not distributed because the code regenerates them exactly.
`tools/verify_dataset.m` compares a regenerated dataset with the reference
checksums in `checksums/` (metadata identical, energies within a relative
tolerance of 1e-6), for example `verify_dataset('Dataset_v2')`,
`verify_dataset('Dataset_v3')` or `verify_dataset('Dataset_v4')`.

## Result tables

| File | Content |
|---|---|
| T01 | pooled NMSE, mean over configurations, mean per sample |
| T02 to T05 | NMSE per configuration, SNR, TDL profile, Doppler shift |
| T06 | 2x8 TDL-C per SNR, with three LMMSE estimators |
| T07 | shared model versus dedicated models |
| T08 | unseen configurations |
| T09 | controlled Doppler sweep |
| T10 | -20 and -15 dB |
| T11 | Wilcoxon signed-rank tests and bootstrap confidence intervals |
| T12 | high-SNR samples where the network is worse than LS |
| T13 | layer-wise parameters and FLOPs of Uni-MIMO |
| T14 | parameters, FLOPs and latency of all models |
| T15 | cost of the LS stage |
| T16 | independence of training and test sets |
| T17, T18 | delay-spread mismatch, per SNR and pooled, with statistics |

FLOPs: one multiply-accumulate counts as 2 FLOPs. Convolutions (including
depthwise convolutions and the 1x1 convolution of the attention) are counted
separately from biases, normalization, activations, upsampling, scaling and the
residual addition.

## Files

```
reproduce.m        entry point
src/baseline/      dataset generation, seed-42 training and evaluation
src/revision/      additional test sets, multi-seed and control models, LMMSE, statistics, complexity
src/layers/        custom layers used by the attention baselines
tools/             checksums, dataset check, figures, packaging of results
checksums/         reference checksums of Dataset_v2, Dataset_v3 and Dataset_v4
```

## Citation

If you use this code or the datasets it generates, please cite the paper above.
The full reference will be added here when the paper is published. GitHub also
shows the reference under "Cite this repository" (from `CITATION.cff`).

## Contact

- Thien Huynh-The (corresponding author), thienht@hcmute.edu.vn
- Ngoc-Ha Truong, hatn@hcmute.edu.vn

## License

MIT License, see `LICENSE`.
