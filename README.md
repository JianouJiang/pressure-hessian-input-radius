# An exact ball-filter identity for pressure-Hessian non-locality: receptive fields scale with the local Kolmogorov length

Code and derived data for the paper of the same title by **Jianou Jiang** (Department of Engineering Science, University of Oxford),
2026. The repository also keeps everything of the earlier version of the analysis (the
eight-radius ensembles, their controls and figures), which remains valid.

![Schematic of the measurement](results/figures/fig1_schematic.png)

## What the paper shows

The pressure Hessian couples each velocity gradient to the whole flow. The part of the pressure term of the strain equation,
`B_p = -S:H`, that is sourced outside a ball of radius `R` is exactly `B_ext(R) = -S : T_R H`, the local strain contracted with the
ball-averaged pressure Hessian: the pressure-term counterpart of the ball filter that separates locally and non-locally induced strain.
One FFT convolution per radius therefore gives the exterior contribution at every grid point of a stored simulation.

Applied to random cubes of public simulations of isotropic turbulence in the Johns Hopkins Turbulence Databases (Taylor-scale Reynolds
numbers 418, 613 and 1257-1301):

- the median source radius, within which half of the points of a strain bin recover `B_p` to within half its magnitude, falls from about
  13 to 4 Kolmogorov lengths as the strain intensifies, yet equals about **9 local Kolmogorov lengths** `eta K^(-1/4)` in every strain
  bin of the best-resolved simulation, and 8-10 in the other samples;
- the collapse survives **dense radii** (31 radii 0.555 eta apart instead of eight), uncensored radii up to 40 eta on 320^3
  cubes, 20 further cubes, **five stored snapshots at R_lambda ~ 1300** pooled with snapshot-level resampling, ten stored times
  at R_lambda = 418, a spectral cut to the resolutions of the coarser simulations and a **manufactured-solution test** against an
  exact spectral reference; under other thresholds, error definitions and small-|B_p| exclusions the effective exponent stays
  between -0.20 and -0.30;
- at fixed strain and enstrophy the velocity-gradient magnitude collapses the radii better than the strain alone; at fixed enstrophy the
  pressure Hessian is sourced within 0.6-0.8 of the radius of the vorticity-induced strain at the same points.

![Median source radius and its collapse](results/figures/fig_prf_collapse.png)

## Layout

| Path | Content |
|---|---|
| `code/acquire_cube.py`, `code/assemble_cube.py` | download a cube (pressure, velocity) from JHTDB in 16^3 blocks and assemble it |
| `code/snapshot_design.py`, `code/snapshot_qc.py`, `code/poisson_range.py` | cube designs of the R_lambda ~ 1300 snapshots 0-3; integrity and Poisson-residual check of an assembled cube; range of the check over the C1301 cubes (Table I) |
| `code/dense_analysis.py` | dense-radius analysis of one cube: `B_ext(R)` at every valid point on 31 radii (or up to 40 eta), exported as histograms and sums |
| `code/dense_lowpass.py` | spectral-resolution test: a C613 cube cut sharply at k eta = 1.93 or 1.35 (the resolutions of C1301 and of the 1024^3 simulation) and analysed on the same grid |
| `code/pool_dense.py` | exact pooling of the dense exports, between-cube or hierarchical (snapshots, then cubes) bootstrap |
| `code/manufactured_solution.py` | manufactured-solution test of the full pipeline against the exact spectral `B_ext(R)` |
| `code/make_numbers_prf.py`, `code/make_sm_tables_prf.py` | macros, Table I and the supplemental tables of the dense-radius analysis |
| `code/fig_prf_collapse.py`, `code/fig_prf_robustness.py`, `code/fig_prf_calibration.py`, `code/fig_prf_closure.py` | Figs. 2, 3 and 6-8 |
| `code/comparison_stats.py` | quantiles (integer or fractional weights), intervals, bootstrap and censoring helpers of the comparisons |
| `code/same_point_export.py`, `code/same_point_pool.py`, `code/same_point_decomposition.py`, `code/comparator_fitting_range.py` | same-point comparison with the vorticity-induced strain and `Q`: equal-mean-square and eventwise radii, cancellation lengths `R_Q`, `R_T` and their decomposition, gradient moments, fitting range |
| `code/matched_comparison.py`, `code/matched_cells_export.py`, `code/matched_cells_pool.py` | matched weak-strain comparison of turbulence and the minimal-Lagrangian-map surrogate (56 and 10 x 10 strain-enstrophy cells) |
| `code/scalar_pressure_export.py`, `code/scalar_pressure_sigma.py`, `code/scalar_pressure_pool.py` | same-point comparison of the scalar pressure and `B_p` (Green's-function sum of `lap p = 2Q`) |
| `code/neighbourhood_export.py`, `code/neighbourhood_pool.py` | collapse with scaling variables averaged over or displaced within a neighbourhood |
| `code/further_cubes_pool.py` | tests of the comparison results on the 20 further cubes |
| `code/make_numbers_comparisons.py` | macros of the comparison numbers and two supplemental tables |
| `code/analyse_cube.py`, `code/cube_base.py`, `code/mlm_surrogate.py`, `code/pool_ensemble.py` | eight-radius analysis of one cube with Gaussian and intermittent control fields, and its pooling |
| `code/make_tables_figures.py`, `code/fig_eigenframe_burgers.py`, `code/fig_concept.py` | numbers, tables and figures of the eight-radius ensembles, eigenframe and Burgers-vortex figures (Figs. 4 and 5), schematic (Fig. 1) |
| `data/datasets.csv` | constants of the three simulations |
| `data/design/` | origin, time index and seed of every cube (`cubes.csv`, `cubes_prf.csv`, one design file per cube, `snapshots_c1301.json`) |
| `data/pooled_dense/` | pooled dense-radius statistics of every sample (including the 40 C613 cubes cut at k eta = 1.93 and 1.35), the surrogates with model spectra, the fixed RMS of `B_p` for the exclusion bands, the Poisson-residual range of the C1301 cubes, the comparator fitting range |
| `data/manufactured_solution/` | results of the manufactured-solution test at three grid spacings |
| `data/comparisons/` | pooled comparisons (same point, matched, scalar pressure, neighbourhood, further cubes) and the settings of the matched comparisons |
| `data/pooled/`, `data/campaigns/`, `data/core/`, `data/burgers/`, `data/spectrum_sensitivity/` | eight-radius ensembles and surrogate variants, centre campaigns, single core, Burgers vortex, Gaussian-spectrum sensitivity |
| `results/` | generated numbers (`numbers_prf.tex`, `numbers_comparisons.tex`, `numbers.tex`, `structure_numbers.tex`), tables (`table_*.tex`, `supplement/table_sm_*.tex`) and figures |

## Reproduce

Python 3.10 or later with the packages in `requirements.txt` (`pip install -r requirements.txt`).

**1. Numbers, tables and figures from the shipped data (seconds).**

```bash
python3 code/make_numbers_prf.py          # results/numbers_prf.tex, results/table_prf_datasets.tex
python3 code/make_sm_tables_prf.py        # results/supplement/table_sm_*.tex
python3 code/make_numbers_comparisons.py  # results/numbers_comparisons.tex, results/supplement/table_sm_{comparator,surrogate}.tex
python3 code/fig_prf_collapse.py; python3 code/fig_prf_robustness.py; python3 code/fig_prf_calibration.py; python3 code/fig_prf_closure.py
python3 code/make_tables_figures.py; python3 code/fig_eigenframe_burgers.py; python3 code/fig_concept.py   # eight-radius ensembles
```

A macro or table row whose pooled input is not in `data/` prints **[pending]**.

**2. Pooled dense-radius statistics from the per-cube exports (minutes).** With the exports of step 3 in `work/dense/`:

```bash
W=work/dense
python3 code/pool_dense.py --seed 26092121 --draws 1000 --check-ensemble data/pooled/ensemble_C613.json --out work/c613.json c613="$W/c613/cube_*.npz"
python3 code/pool_dense.py --gains-from work/c613.json --out work/fresh.json fresh="$W/further/further_*.npz"
python3 code/pool_dense.py --out work/c613_plus_fresh.json c613="$W/c613/cube_*.npz" fresh="$W/further/further_*.npz"
python3 code/pool_dense.py --out work/big.json big="$W/c613_320/*.npz"            # ext_* then new_*: radii to 40 eta
python3 code/pool_dense.py --out work/bigcap.json bigcap="$W/c613_320_capped/*.npz"
python3 code/pool_dense.py --out work/iso1024.json iso1024="$W/iso1024/cube_*.npz"
python3 code/pool_dense.py --out work/lp193.json lp193="$W/lp193/cube_*.npz"       # C613 cubes cut at k eta = 1.93
python3 code/pool_dense.py --out work/lp135.json lp135="$W/lp135/cube_*.npz"       # and at k eta = 1.35
for s in s0 s1 s2 s3 s4; do python3 code/pool_dense.py --out work/$s.json $s="$W/c1301_$s/cube_*.npz"; done
python3 code/pool_dense.py --hier --out work/hier.json s0="$W/c1301_s0/cube_*.npz" s1="$W/c1301_s1/cube_*.npz" \
    s2="$W/c1301_s2/cube_*.npz" s3="$W/c1301_s3/cube_*.npz" s4="$W/c1301_s4/cube_*.npz"
```

The pooling seed is 26092121 and the number of draws 1000 (the defaults) for every pool; the hierarchical pool resamples the five
snapshots `s0`-`s4` first and the cubes within each drawn snapshot second. The bootstrap is seeded and the multiplicities refer to the
order of the files (the sorted glob of each group), so the pools reproduce `data/pooled_dense/`. With the 40 C613 cubes the values on the
eight radii reproduce `data/pooled/ensemble_C613.json` (`--check-ensemble`).

**3. Per-cube dense exports from the simulations (hours per cube, network-bound).** For each design file in `data/design/cubes/`:

```bash
python3 code/acquire_cube.py  --design data/design/cubes/C1301_s0_cube_00.json --out cubes/C1301_s0_cube_00
python3 code/assemble_cube.py --design data/design/cubes/C1301_s0_cube_00.json --out cubes/C1301_s0_cube_00
python3 code/snapshot_qc.py cubes/C1301_s0_cube_00/cube.npz       # accept if poisson_ratio is inside poisson_gate_range of data/design/snapshots_c1301.json
python3 code/dense_analysis.py --cube cubes/C1301_s0_cube_00/cube.npz --dataset c1301_s0 --analytic \
    --rms-json data/pooled_dense/rms_Bp_C613.json --out work/dense/c1301_s0/cube_00.npz
```

| Sample | Design files | `dense_analysis.py` options (all with `--rms-json data/pooled_dense/rms_Bp_C613.json`) |
|---|---|---|
| C613, 40 cubes | `C613_cube_XX` | `--dataset c613` (discrete ball) |
| C613, 40 cubes cut at k eta = 1.93 and 1.35 | `C613_cube_XX` | `code/dense_lowpass.py --kcut 1.93` and `--kcut 1.35` (which call `dense_analysis.py --dataset c613`) |
| C613, 20 further cubes | `C613_further_XX` with `"used": true` | `--dataset c613` |
| C613, 30 cubes of 320^3 | `C613_320_ext_XX`, `C613_320_new_XX` (`"used": true`) | `--dataset c613 --rmax 40`, and on the same cubes `--dataset c613 --crop 240` (radii capped at 17.8 eta on the same 168^3 points) |
| C1301, snapshot 4 | `C1301_cube_XX` | `--dataset c1301 --analytic` |
| C1301, snapshots 0-3 | `C1301_s<k>_cube_XX` (a spare replaces a cube that fails the check) | `--dataset c1301_s<k> --analytic` |
| 1024^3, ten stored times | `1024_cube_XX` | `--dataset iso1024 --analytic` |

Name the exports as in step 2 (`work/dense/c613/cube_XX.npz`, `further/further_XX.npz`, `c613_320/ext_XX.npz` and `new_XX.npz`,
`c613_320_capped/` likewise, `lp193/cube_XX.npz`, `c1301_s<k>/cube_XX.npz`, `iso1024/cube_XX.npz`): the bootstrap multiplicities follow the
sorted order of the files. Saved as `work/qc/<design name>.json`, the outputs of `code/snapshot_qc.py` give, with the `.json` records of the snapshot-4 exports, the
Poisson-residual range of Table I (`code/poisson_range.py`, `data/pooled_dense/poisson_C1301.json`).
`python3 code/snapshot_design.py --check` confirms that the snapshot design files follow from their seeds. The downloads use the public
JHTDB testing token unless `JHTDB_TOKEN` is set. The per-cube dense exports (2-6 MB each) are in `per_cube_dense_exports.tar.gz` of the
[release](../../releases) (908 MB, with its own README and SHA256SUMS); this step regenerates them.

**4. Manufactured solution (minutes; 256^3 FFTs).**

```bash
python3 code/manufactured_solution.py --heta 0.555 --out work/h0555_disc.json
python3 code/manufactured_solution.py --heta 0.555 --analytic --out work/h0555_ana.json
python3 code/manufactured_solution.py --heta 1.53 --analytic --out work/h153_ana.json
python3 code/manufactured_solution.py --heta 1.53 --out work/h153_disc.json
python3 code/manufactured_solution.py --heta 2.19 --analytic --out work/h219_ana.json
```

The field seed is 20260929 (the default); the results reproduce `data/manufactured_solution/`.

**5. Pooled statistics of the eight-radius ensembles (minutes).** Download `per_cube_exports.tar.gz` from the
[release](../../releases) (640 MB), extract it, and pool, for example:

```bash
tar -xzf per_cube_exports.tar.gz
E=per_cube_exports
python3 code/pool_ensemble.py --dns $E/C613/cube_*/dns.npz --gauss $E/C613/cube_*/gauss.npz --mlm $E/C613/cube_*/mlm.npz \
    --kmeas $E/C613/cube_*/dns_measured_mean.npz --out ensemble_C613.json
python3 code/pool_ensemble.py --dns $E/C1301/cube_*/dns.npz --gauss $E/C1301/cube_*/gauss.npz --out ensemble_C1301.json
python3 code/pool_ensemble.py --dns $E/1024/cube_*/dns.npz --gauss $E/1024/cube_*/gauss.npz --out ensemble_1024.json
```

The bootstrap is seeded, so the pooled files reproduce `data/pooled/` exactly. The per-cube exports of `analyse_cube.py` come from

```bash
python3 code/analyse_cube.py --root cubes/C613_cube_00 --cube cube.npz --side 192 --dataset c613 --tag dns   --seed 26092211 --out dns.npz
python3 code/analyse_cube.py --root cubes/C613_cube_00 --cube cube.npz --side 192 --dataset c613 --tag gauss --seed 26092211 --out gauss.npz
```

Seeds are 26092211 + i for C613 cube i, 26092241 + i for C1301 and 26092261 + i for the 1024^3 simulation. C1301 and the 1024^3 simulation
use `--dataset c1301 --analytic` and `--dataset iso1024 --analytic`. The intermittent surrogate uses `--tag mlm` (variants:
`--mlm-tau 0.3`, `--mlm-tau 1.2`, `--mlm-generations 4`), and the measured-mean rebinning uses `--tag dns --kmean-scale 0.8209`.
The surrogates whose spectra match the parent's gradient variance (`data/pooled_dense/surrogates_model.json`) use `--tag gauss --spec model`
and `--tag mlm --spec model` with the same seeds on the 40 C613 cubes, pooled with `code/pool_ensemble.py --dns ... --gauss ... --mlm ...`.

**6. Comparisons (per-cube exports, then pooling; minutes to hours).** The pooled results are shipped in `data/comparisons/`; the
per-cube exports they come from are not, and are regenerated as follows (paths as in the scripts' defaults; every script documents its
inputs in its header).

- *Same point, vorticity-induced strain and `Q`* (`same_point_C613.json`, `same_point_decomposition_C613.json`,
  `data/pooled_dense/comparator_fitting_range.json`): `code/same_point_export.py --cube ... --replay per_cube_exports/C613/cube_XX/dns.npz`
  for the 40 C613 cubes and `--mlm-regen ... --seed 26092211+i --ref .../mlm.npz` for cubes 00-09, then `code/same_point_pool.py`,
  `code/same_point_decomposition.py` and `code/comparator_fitting_range.py` (2000 draws, seed 26092404).
- *Matched weak-strain comparison* (`matched_C613.json`, `matched_cells_C613.json`): `code/matched_comparison.py --exports per_cube_exports`
  (the exports of step 5; seeds 26092401-26092404 in `data/comparisons/matched_parameters.json`); `code/matched_cells_export.py` for the
  40 cubes (`dns`, and `mlm` with seed 26092211 + i, generations 6, displacement 0.6) and cubes 00-09 (`mlm_gen4`: generations 4;
  `mlm_tau0p3`, `mlm_tau1p2`: displacement 0.3, 1.2), then `code/matched_cells_pool.py`.
- *Scalar pressure* (`scalar_pressure_*.json`): `code/scalar_pressure_export.py --mode sigma` on the ten cubes `C613_320_ext_XX`,
  `code/scalar_pressure_sigma.py`, `code/scalar_pressure_export.py --mode export --sigmaA <sigma_A> --gate-b`, `--mode gate_a`, then
  `code/scalar_pressure_pool.py` (2000 draws, seed 2609260401).
- *Neighbourhood variables* (`neighbourhood_C613.json`): `code/neighbourhood_export.py --ref per_cube_exports/C613/cube_XX/dns.npz` for the
  40 C613 cubes, then `code/neighbourhood_pool.py --replay` (1000 draws, seed 26092121).
- *Further cubes* (`further_cubes_C613.json`): for further cube j, `code/analyse_cube.py --tag dns`, `code/same_point_export.py`, and
  `code/matched_cells_export.py` for `dns` and `mlm` (seed 26092611 + j), collected as `work/further_cubes/further_XX/{dns,ladder,cells_dns,cells_mlm}.npz`,
  then `code/further_cubes_pool.py` (2000 draws, seed 26092541, 98.75 % intervals).

Quantiles of surrogate mixtures reweighted to the turbulence's composition use fractional weights (`code/comparison_stats.py`). Exact
regeneration of the surrogate fields needs the NumPy/SciPy versions of the stored exports (NumPy 2.4, SciPy 1.18).

## Data sources

The simulations are served by the Johns Hopkins Turbulence Databases (https://turbulence.idies.jhu.edu): dataset `isotropic8192` (README
snapshots 0-5) and dataset `isotropic1024coarse` (stored frames 251, 751, ..., 4751). Please cite the database (Li et al., J. Turbul. 9,
N31, 2008; Perlman et al., SC'07, 2007) and the simulations (Yeung, Zhai & Sreenivasan, PNAS 112, 12633, 2015; Yeung, Sreenivasan & Pope,
Phys. Rev. Fluids 3, 064603, 2018) when using them.

## Citation

J. Jiang, *An exact ball-filter identity for pressure-Hessian non-locality: receptive fields scale with the local Kolmogorov length*,
manuscript (2026). Code and data: https://github.com/JianouJiang/pressure-hessian-input-radius. See `CITATION.cff`.

## Licence

Code: MIT licence (`LICENSE`). Derived data in `data/`, `results/` and the release archive: CC BY 4.0.
