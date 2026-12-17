# FEAD: inherited Schur solver for heterogeneous torsion

Code and numerical data for *An inherited Schur solver with certified local stress comparisons in heterogeneous torsion*. This is the FEAD reproduction snapshot. It is separate from the earlier CMAME repository and contains no manuscript draft.

- `src/`: inherited Schur and matched comparator implementations.
- `data/inputs/`: fixed meshes, case definitions and parameters.
- `data/recorded/`: reference outputs, stopping records and timing logs.
- `scripts/`: benchmark runners, exact reference-element verification and plotting.
- [Additional experiments for Tables 3–4](README_ADDITIONAL_EXPERIMENTS.md): phase timing and the contrast–tolerance sweep.
- [Final manuscript artwork instructions](README_FINAL_ARTWORK.md).

The numerical run records are under `data/recorded`, with frozen inputs and independent
discrete reference vectors under `data/inputs`. `src/kernels.py` is shared by both solver
drivers. The published timings were obtained on the environment recorded in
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
- Table 1 and Eq. (12): `data/inputs/twin_summary.csv` and `nonlinear_certificate_factors.csv`.
- Table 2 and timing percentages: `paired.csv`, `paired_summary.csv`, `paired_savings.csv` and `phases.csv`.
- Table 3: [phase timings](data/additional/phases/phase_summary.csv) and [paired phase records](data/additional/phases/phase_selected_runs.csv).
- Table 4: [contrast–tolerance summaries](data/additional/contrast/summary.csv) and [run histories](data/additional/contrast/runs.jsonl).
- Tables 5 and 6: `elastic_mesh_differences.csv` and `elastic_stopping.csv` (Tables 3 and 4 in the pre-expansion manuscript).
- Table S1: `elastic_timings_raw.csv` and `elastic_timing_summary.csv`.
- Figs. 1–3: geometry/stress inputs, `paired.jsonl` and `elastic_history.json`, read by `make_figures.py`.
- Appendix A.5: `scripts/verify_reference_element.py`, checking rational principal minors and the bubble ratio.
