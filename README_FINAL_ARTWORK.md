# Final submission artwork
Figure 1 follows the original script. Figures 2 and 3 use the Nature-inspired script.
From the extracted archive root:
  mkdir -p final_artwork_cache
  MPLCONFIGDIR=$PWD/final_artwork_cache OPENBLAS_NUM_THREADS=1 python scripts/make_final_artwork.py . --out final_artwork_preview
Outputs are under final_artwork_preview/revised. Use figures 2 and 3 there; the alternate Figure 1 in that output is a preview only, and is not the Figure 1 selected in the manuscript. The archived tables, raw records and the original figure generator are unchanged.
