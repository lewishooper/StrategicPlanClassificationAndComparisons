PROJECT_CONTEXT.md
# Project Context — Strategic Plan Classification

## Objective
Cluster and consolidate ~577 strategic directions from ~128 Ontario hospitals
into ~5–7 interpretable, reusable themes using semantic embeddings and clustering.

## Key Design Decisions
- Use SentenceTransformers (all-MiniLM-L6-v2) for embeddings
- Use reticulate with a pinned conda env (sbert_hdbscan)
- Separate embedding generation (Python) from clustering (R)
- Prefer k-means / spherical k-means for final themes
- Use HDBSCAN for exploratory diagnostics only
- Use RStudio Project + config.yml for reproducibility

## Environment
- RStudio Project at: E:/StrategicPlanClassificationAndComparisons
- reticulate pinned via .Rprofile:
  - RETICULATE_PYTHON = miniconda3/envs/sbert_hdbscan/python.exe
  - RETICULATE_AUTOCONFIGURE = FALSE

## Configuration
- config.yml at project root
- Uses `config` R package
- Default config only (no env switching yet)

## Current Status
- Project scaffolding complete
- config.yml validated
- Ready to implement scripts/01_prep_text.R
