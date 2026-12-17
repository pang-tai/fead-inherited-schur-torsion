# Reproduction files: inherited Schur torsion

The numerical run records are under `data/recorded`, with frozen inputs and independent
discrete reference vectors under `data/inputs`. `src/kernels.py` is shared by both solver
drivers. The archived timings were obtained on the environment recorded in
`data/recorded/environment.json`; different BLAS libraries and machines will change times.
Python 3.10 or newer is suitable for the source syntax; the recorded timings used Python 3.14.3.
Install versions compatible with the Python interpreter (see `requirements.txt`).

From this folder, with a fresh output directory:

```sh
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLBACKEND=Agg
python scripts/verify_reference_element.py
python scripts/reproduce_nonlinear.py --smoke
python scripts/reproduce_nonlinear.py --smoke-rect
python scripts/reproduce_nonlinear.py
python scripts/reproduce_elastic_references.py
python scripts/reproduce_elastic_timings.py
python scripts/make_figures.py
```

Replays write only to `new_results/` and `new_figures/`. Use `FEAD_OUTPUT` to
select a different results directory. The nonlinear replay includes direct chord,
block-diagonal PCG, refreshed Newton, recurrence Schur, and explicit-at-every-step Schur.
The latter is retained for the implementation comparison and Table 1's same-state decomposition.
The elastic timings use wall seconds with a separate symmetric block-factor PCG implementation.
The three linear-grid differences and the stopping-policy statistics are supplied as recorded
data, together with an independent finest-grid replay. The algebraic certificate is assessed
against fixed discrete references, not physical measurements or continuum truth.

## Evidence map
- Tables 3 and 4: phase and contrast/tolerance files under data/additional. See README_ADDITIONAL_EXPERIMENTS.md.
- Table 1 and Eq. (12): `data/inputs/twin_summary.csv` and `nonlinear_certificate_factors.csv`.
- Table 2 and timing percentages: `paired.csv`, `paired_summary.csv`, `paired_savings.csv` and `phases.csv`.
- Tables 5 and 6: `elastic_mesh_differences.csv` and `elastic_stopping.csv`.
- Table S1: `elastic_timings_raw.csv` and `elastic_timing_summary.csv`.
- Fig. 1: the original artwork generator `scripts/make_figures.py`. Figs. 2–3: `scripts/make_final_artwork.py`; instructions in README_FINAL_ARTWORK.md.
- Appendix A.3: `scripts/verify_reference_element.py`, checking rational principal minors and the bubble ratio.

Observed terminal band-vector errors for the four Table 2 solvers are summarized in data/additional/terminal_accuracy_table2.csv (40 archived runs per solver). These are measured against the discrete reference, not additional stopping criteria.

## Independent checks and provenance

- Run `python scripts/rebuild_table6.py` to regenerate the Table 6 stopping-policy summary from the archived iteration histories. The replay checks all 96 recorded stopping decisions.
- Run `python scripts/replay_homogeneous_rectangle.py` to reproduce the three-grid elastic benchmark of Section 7.1.
- The independent displacement-warping formulation and its original result CSV are in `provenance/warping_reference`. The 320-strip shoulder-band comparison gives approximately +0.006107 MPa for depths 0.98 mm and 1.00 mm.
- `provenance/stopping_policy_original` and `provenance/material_sensitivity_original` preserve the original scripts and records. The current Table 6 replay also includes the subsequently added residual threshold.
- `provenance/curved_geometry_original` records the historical geometry generator. Its GEOS path is platform-specific; see `SCHUR_GEOS`. The current solver replay uses the frozen meshes in `data/inputs` and does not require that generator.
- `verification` includes earlier curved and affine smoke runs and the table/analytical replay outputs. The Supplementary Table S1 Word file accompanies the manuscript separately rather than in this public repository.
