# Additional FEAD experiments

- Table 3: phase timings regrouped from the archived baseline. The extraction reconciles each phase sum against total CPU.
- Table 4: three compliance ratios x two relative accuracy targets x three solvers x five cyclically rotated paired repetitions, all on the same 19,549-DOF twin-inclusion mesh. CPU timings, independent references and statewise checks are saved.
- Tables 5 and 6 are the former Tables 3 and 4 (specimen). Their results are unchanged. The original README.md refers to their former numbering.
- This repository contains both the baseline and the additional results. No Word manuscript is included.

With the package requirements installed, set PYTHONPATH to the src and scripts directories, and set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, VECLIB_MAXIMUM_THREADS, MKL_NUM_THREADS and BLIS_NUM_THREADS to 1. The timings used native arm64 and the versions recorded in protocol.json. Start from the extracted archive root and use fresh output directories:

    python scripts/phase_breakdown.py . phase_rebuild
    FEAD_OUTPUT=new_driver_workspace python scripts/contrast_tolerance.py . contrast_replay
