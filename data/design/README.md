# Cube designs

`cubes.csv` lists the cubes of the three original ensembles and `cubes_prf.csv` the cubes added for the dense-radius re-analysis:
simulation, README snapshot, JHTDB dataset, service time index, native-grid origin (0-based), side, the seed of the origin draw, the role
(cube or ordered spare), whether the cube was used (empty for the snapshot cubes, whose use follows from the integrity check), and for an
extended cube the cube it contains. One JSON file per cube in `cubes/` is
the input of `code/acquire_cube.py` and `code/assemble_cube.py`.

Original ensembles (192^3 points):

- **C613** (JHTDB `isotropic8192`, service time index 6 = README snapshot 5): 40 cubes. Origins drawn uniformly on the 16-point block
  lattice with NumPy `default_rng(26092101)` (cubes 00-09) and `default_rng(26092301)` (cubes 10-39), rejected only for overlap (with
  each other and with the 512^3 tile (14,6,7) of the single core).
- **C1301** (JHTDB `isotropic8192`, service time index 5 = README snapshot 4): 10 cubes, `default_rng(26092311)`, rejected for overlap.
- **1024** (JHTDB `isotropic1024coarse`): 10 cubes, one per stored frame 251, 751, ..., 4751 (0.5 large-eddy turnover times apart),
  origins with `default_rng(26092321)`.

Added for the dense-radius re-analysis:

- **C1301 snapshots 0-3** (`C1301_s<k>_cube_XX.json`, `C1301_s<k>_spare_1X.json`; service time indices 1-4): 10 cubes and 2 ordered
  spares per snapshot, with the rule of the snapshot-4 cubes and the seeds 26092931 (snapshot 0), 26092711 (1), 26092932 (2) and
  26092933 (3). `snapshots_c1301.json` holds the documented constants of each snapshot, the origins, the rule and the range of the
  Poisson-residual check (`code/snapshot_qc.py`); `code/snapshot_design.py` regenerates all of these files. A spare replaces only a cube
  that fails the check.
- **C613 further cubes** (`C613_further_XX.json`, 192^3): 20 cubes and 4 ordered spares placed after the comparisons on the 40 original
  cubes had been specified. Origins drawn with `default_rng(26092501)`, `rng.integers(0, 501, size=3) * 16` per draw, rejected when
  overlapping the single core tile, an original cube or an accepted further cube, or when lying within 68 native points (Chebyshev,
  periodic) of a centre of the earlier centre-based campaigns; the rejections depend on those centres, so the seed alone does not
  regenerate the list. Cube 09 failed the integrity check and was replaced by spare 20 (`used`).
- **C613 320^3 cubes**: 10 cubes that extend further cubes by 64 points on each side (`C613_320_ext_XX.json`, `extends`), and 20 new
  cubes with 8 ordered spares (`C613_320_new_XX.json`, `default_rng(2609260201)`, the same kind of rejection rule with a 68-point halo).
  They carry the radii up to 40 eta (`code/dense_analysis.py --rmax 40`) and, on the same points, the capped radii (`--crop 240`).
