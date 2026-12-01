# Figures and Tables

Which figure or table answers which hypothesis in [HYPOTHESES.md](HYPOTHESES.md), and what logged
data it is built from. Everything is produced by a script from the run folders, never by hand
([§5](HYPOTHESES.md#5-analysis-rules-fixed-in-advance), rule 2). The IDs (F1, T1, ...) are meant
to become the output file names.

Written on 2026-11-25 while the main runs were in progress. By then the E1 runs at η 0, 0.2 and
0.4, E1b, and the pair-flip CE runs had finished and had been looked at. The items in
[section 5](#5-post-hoc-additions-exploratory) were added after that and are exploratory.

---

## 1. Data each run provides

Every run folder `results/raw/<name>/` contains:

| File | Contents |
|---|---|
| `epochs.csv` | One row per epoch. Epoch 0 is the untrained network. Always: `test_acc`, `val_acc_noisy`, `val_acc_clean`, `fit_clean`, `recovered`, `memorized`, `train_acc_noisy`, `loss_clean`, `loss_corrupted`, `auroc_loss`, `train_loss`, `seconds`. Small-loss and Co-teaching add `forget_rate`, `sel_precision`, `sel_fraction`. Co-teaching also adds `test_acc_net2` and `sel_precision_net2`. |
| `per_sample/epoch_NNN.npz` | `loss`, `pred` and `margin` for each of the 45,000 training samples, in `train_idx` order |
| `labels.npz` | `y_true`, `y_noisy` and `is_corrupted` for all 50,000 images in the original order, plus `train_idx` and `val_idx` |
| `config.json` | All settings, the realized noise rates `noise_rate_train` and `noise_rate_val`, the git commit, the torch version and the GPU |
| `train.log` | The readable log, including `resuming` and `RUN FAILED` lines |

To match per-sample data with labels, index the labels with `train_idx`:
`is_corrupted[train_idx]`, `y_true[train_idx]`, `y_noisy[train_idx]`.

For Co-teaching, all per-sample data and every metric without `_net2` come from network 1.

## 2. Conventions

1. Epoch 0 is drawn in curves but left out of every computed number: `t_cross`, `t_clean90`,
   `t_mem50`, peaks and the ES epoch. At epoch 0 the network is at chance, and `recovered` vs
   `memorized` is a coin flip.
2. **ES epoch** = the epoch in 1–60 with the highest `val_acc_noisy`. Ties go to the earliest.
   Never use `val_acc_clean` or `test_acc` for this ([§5](HYPOTHESES.md#5-analysis-rules-fixed-in-advance), rule 1).
3. Seeds: mean ± sample standard deviation (ddof = 1). Values from a single seed are marked "1 seed".
4. All definitions and thresholds are the ones in [§2](HYPOTHESES.md#2-operational-definitions).

---

## 3. Main figures and tables

### E1: noise sweep ([§3](HYPOTHESES.md#3-descriptive-hypotheses))

Runs: `clean_ce_s0`, `sym0.2_ce_s0`, `sym0.4_ce_s{0,1,2}`, `sym0.6_ce_s0`, `sym0.8_ce_s0`,
and `pair0.4_ce_s{0,1,2}` from E3 for comparison.

| ID | What it shows | Data | Answers |
|---|---|---|---|
| **F1** | `fit_clean`, `recovered` and `memorized` against epoch, one panel per η (0.2, 0.4, 0.6, 0.8). Vertical lines at `t_cross`, `t_clean90` and `t_mem50`. At η 0.4: the mean line with a min–max band over the seeds. | `epochs.csv` | H1.1, H1.2, E1-X2 |
| **F2** | `test_acc` against epoch, one line per η including 0. A marker on each run's ES epoch. | `epochs.csv` | H1.3, H1.4 |
| **F3** | `peak_drop` against η. The error bar at 0.4 is the seed std. | T1 | H1.4 |
| **T1** | One row per CE run (symmetric, then pair-flip). Columns: realized noise rate (train / val), `t_clean90`, `t_mem50`, `t_cross`, test peak and its epoch, final test, `peak_drop`, ES epoch, test at ES, AUROC max and its epoch, final AUROC. One extra row each for the η 0.4 mean ± std. Verdict columns for H1.1 and H1.2. | `epochs.csv`, `config.json` | H1.1–H1.4, E1-X, H2.1, H2.2, E2-X |

### E1b: random labels ([§3](HYPOTHESES.md#3-descriptive-hypotheses))

Runs: `sub10k_clean_ce_s0` and `sub10k_random_ce_s0`. Both use 10,000 images and 150 epochs, with 1 seed.

| ID | What it shows | Data | Answers |
|---|---|---|---|
| **F4** | `train_acc_noisy` (solid) and `test_acc` (dashed) against epoch, true vs random labels. Horizontal lines at 0.99 and at 0.10 (chance). | `epochs.csv` | H1b.1, H1b.2 |
| **T2** | One row per run: first epoch with `train_acc_noisy ≥ 0.99`, final `train_acc_noisy`, final `test_acc`. | `epochs.csv` | H1b.1, H1b.2 |

`train_acc_noisy` is the accuracy against the labels the network was trained on, which here are
the random labels. That is what "fitting" means in H1b.

### E2: clean vs. corrupted separability ([§3](HYPOTHESES.md#3-descriptive-hypotheses))

Runs: the E1 CE runs at η 0.2, 0.4 and 0.6, plus `pair0.4_ce_s{0,1,2}`.

| ID | What it shows | Data | Answers |
|---|---|---|---|
| **F5** | `auroc_loss` against epoch, one line per η, with pair-flip 0.4 dashed. A dot on each run's `t_cross` and a line at 0.5. | `epochs.csv` | H2.1, H2.2, E2-X |
| **F6** | Histograms of per-sample loss, clean vs corrupted, for `sym0.4_ce_s0` at epoch 1, at the AUROC-max epoch and at epoch 60. A second row shows `pair0.4_ce_s0`. | `per_sample/`, `labels.npz` | illustrates H2.1, H2.2 |

The numbers for H2.1, H2.2 and E2-X are columns of T1.

### E3: methods ([§4](HYPOTHESES.md#4-confirmatory-hypotheses-e3-methods))

Runs: `{sym,pair}0.4_{ce,smallloss,coteach}_s{0,1,2}`. The symmetric CE runs are shared with E1.

| ID | What it shows | Data | Answers |
|---|---|---|---|
| **F7** | `test_acc` against epoch for CE, small-loss and Co-teaching, as the mean with a min–max band over the 3 seeds. Two panels: symmetric and pair-flip. Vertical line at T_k = 10. | `epochs.csv` | H3.1–H3.3, E3-X |
| **F8** | `sel_precision` against epoch for small-loss vs Co-teaching, as the mean with a band. Horizontal line at 1 − realized η, vertical line at T_k. Two panels. | `epochs.csv` | H3.3, H3.4, E3-X |
| **T3** | One row per method × noise type: final `test_acc` as mean ± std and per seed. For CE, also test at the ES epoch as mean ± std. | `epochs.csv` | H3.1–H3.3 |
| **T4** | The decision rule from §4, for each noise type: Co-teaching vs CE (final), Co-teaching vs CE at ES, and Co-teaching vs small-loss (final). Columns: difference of means, 2 × the larger std, "A ≥ B in every seed", and the verdict. | T3 | H3.1, H3.2, H3.3 |
| **T5** | One row per selection method × noise type: mean `sel_precision` over epochs 31–60 (the second half), minimum `sel_precision` over epochs 11–60, 1 − realized η, and whether H3.4 holds. | `epochs.csv`, `config.json` | H3.3, H3.4 |

---

## 4. Optional runs (exploratory, [§5](HYPOTHESES.md#5-analysis-rules-fixed-in-advance) rule 6)

These are in `results/kaggle/` and ran on a T4 in fp16. Compare them only with runs from the same
folder. That is why `optional_a.txt` repeats `sym0.4_ce_s0` and `sym0.4_coteach_s0` there.

| ID | What it shows | Runs |
|---|---|---|
| **O1** | Augmentation: `memorized` and `test_acc` against epoch, with and without augmentation | `sym0.4_ce_s0`, `sym0.4_ce_aug_s0` |
| **O2** | τ mis-specification: final test and test at ES against τ ∈ {0.3, 0.4, 0.5} | `sym0.4_coteach_s0`, `sym0.4_coteach_tau{0.3,0.5}_s0` |
| **O3** | GCE vs CE: `test_acc` against epoch, symmetric and pair-flip | `sym0.4_gce_s0`, `pair0.4_gce_s0`, `sym0.4_ce_s0` |
| **O4** | CIFAR-10N (worst label): `test_acc` against epoch for each method, plus its realized noise rate | `c10n-worst_{ce,smallloss,coteach}_s0` |

`pair0.4_gce_s0` has no Kaggle CE partner. Compare it with the L4 `pair0.4_ce_s0` and say that
the hardware differs.

## 5. Post hoc additions (exploratory)

Added after seeing the first finished runs. They are reported next to the pre-registered numbers
and do not replace them.

| ID | What it shows | Why it was added | Context for |
|---|---|---|---|
| **X1** | "Dip" = highest `test_acc` up to `t_cross` minus lowest `test_acc` after `t_cross` | At η 0.2, test accuracy falls during memorization and then rises above its early peak, so `peak_drop` does not register the drop | H1.3 |
| **X2** | `t_clean50` vs `t_mem50`, and `fit_clean − memorized` per epoch | With the 0.90 threshold, `t_clean90` comes after `t_mem50` even in runs where clean samples lead at every epoch | H1.2 |
| **X3** | `val_acc_noisy` next to `val_acc_clean` and `test_acc`: how well the noisy validation set picks the ES epoch | Under pair-flip, `val_acc_noisy` is almost flat, and the ES epoch varies widely between seeds | H3.2 |

## 6. Supporting material (no hypothesis)

| ID | What it shows | Data | Purpose |
|---|---|---|---|
| **S1** | Heatmaps of the realized transition matrix for `sym0.4_ce_s0` and `pair0.4_ce_s0` | `labels.npz` | Explains the two noise models and checks them against [§1](HYPOTHESES.md#1-frozen-design) |
| **S2** | Run inventory: name, epochs, realized noise rate, git commit and uncommitted flag, GPU, torch, mean s/epoch, number of resumes, failures | `config.json`, `train.log`, `epochs.csv` | §5 rules 4 and 5, reproducibility |
| **S3** | Every epoch after 20 where `test_acc` falls by more than 0.10 from the previous epoch | `epochs.csv` | Covers the instability observation in the [deviations log](HYPOTHESES.md#7-deviations-log) |
| **S4** | `results/pilot.png` (already made by `scripts/plot_pilot.py`) | pilot runs | [§6](HYPOTHESES.md#6-pilot-protocol-the-only-allowed-tuning), the LR / epoch choice |
