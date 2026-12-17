# Additional FEAD experiments

- Table 3: phase timings regrouped from the archived baseline. The extraction reconciles each phase sum against total CPU.
- Table 4: three compliance ratios x two relative accuracy targets x three solvers x five cyclically rotated paired repetitions, all on the same 19,549-DOF twin-inclusion mesh. CPU timings, independent references and statewise checks are saved.
- Tables 5 and 6 report the specimen results. The main README maps all tables to records.
- Baseline repository: https://github.com/pang-tai/fead-inherited-schur-torsion. This archive contains the additional results.

With the package requirements installed, set PYTHONPATH to the src and scripts directories, and set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, VECLIB_MAXIMUM_THREADS, MKL_NUM_THREADS and BLIS_NUM_THREADS to 1. The timings used native arm64 and the versions recorded in protocol.json. Start from the extracted archive root and use fresh output directories:

    python scripts/phase_breakdown.py . phase_rebuild
    FEAD_OUTPUT=new_driver_workspace python scripts/contrast_tolerance.py . contrast_replay
