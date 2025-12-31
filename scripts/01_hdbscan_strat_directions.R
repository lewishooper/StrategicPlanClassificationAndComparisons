###############################################################################
#rm(list=ls())
# 01_hdbscan_strat_directions.R
#
# Goal:
#   - Prepare strategic direction text (heading-weighted)
#   - Create/confirm Python environment for sentence-transformers
#   - Generate embeddings with: sentence-transformers/all-MiniLM-L6-v2
#   - Cluster with HDBSCAN
#   - Output cluster assignments + summaries + exemplars for labeling
#
# Notes:
#   - Run SECTION 0 first, then proceed sequentially.
#   - Designed to be troubleshootable (stop early if something fails).
###############################################################################

# =========================
# SECTION 0 — CONFIGURATION
# =========================

# ---- File paths (EDIT THESE) ----


INPUT_PATH  <- "E:/StrategicPlanClassificationAndComparisons/results/forClustering.rds"  # or .rds
INPUT_TYPE  <- "rds"  # "csv" or "rds"

OUTPUT_DIR  <- "E:/StrategicPlanClassificationAndComparisons/Output_HDBSCAN"
dir.create(OUTPUT_DIR, recursive = TRUE, showWarnings = FALSE)

# ---- Column names (EDIT THESE to match your df) ----
COL_FAC       <- "FAC"
COL_HOSPITAL  <- "Hospital"
COL_TYPE      <- "Facility_Type"      # Small / Large / Teaching
COL_HEADING   <- "L1_Heading"        # required
COL_DESC      <- "L1_Text"   # can be empty/NA

# ---- Text construction settings ----
HEADING_WEIGHT <- 2     # heading repeated this many times
MAX_DESC_CHARS <- 1200  # truncate very long descriptions (keeps intent, avoids multi-topic)

# ---- HDBSCAN settings (initial defaults) ----
HDBSCAN_MINPTS <- 4     # reasonable starting point for N~577
# NOTE: we will compute distances on embeddings; you can tune later.

# ---- Reticulate / Python settings ----
# Strategy:
# 1) Detect conda
# 2) Prefer a dedicated env name (create if missing)
# 3) Install minimal packages if missing
CONDA_ENV_NAME <- "sbert_hdbscan"

# ---- Sentence Transformer model ----
ST_MODEL <- "sentence-transformers/all-MiniLM-L6-v2"

# =========================
# SECTION 1 — R PACKAGES
# =========================

required_pkgs <- c(
  "dplyr", "stringr", "readr", "dbscan", "tibble"
)

to_install <- setdiff(required_pkgs, rownames(installed.packages()))
if (length(to_install) > 0) install.packages(to_install)

library(dplyr)
library(stringr)
library(readr)
library(dbscan)
library(tibble)

# =========================
# SECTION 2 — LOAD DATA
# =========================

message("SECTION 2: Loading data...")

if (INPUT_TYPE == "csv") {
  df_raw <- readr::read_csv(INPUT_PATH, show_col_types = FALSE)
} else if (INPUT_TYPE == "rds") {
  df_raw <- readRDS(INPUT_PATH)
} else {
  stop("INPUT_TYPE must be 'csv' or 'rds'.")
}

message("Rows loaded: ", nrow(df_raw))
message("Columns: ", paste(names(df_raw), collapse = ", "))

# Basic column existence check
needed_cols <- c(COL_FAC, COL_HOSPITAL, COL_TYPE, COL_HEADING, COL_DESC)
missing_cols <- setdiff(needed_cols, names(df_raw))
if (length(missing_cols) > 0) {
  stop("Missing required columns: ", paste(missing_cols, collapse = ", "))
}

# =========================
# SECTION 3 — DATA PREP
# =========================

message("SECTION 3: Cleaning + constructing full_text...")

# Helper: safe UTF-8 conversion
to_utf8 <- function(x) {
  x <- as.character(x)
  x[is.na(x)] <- ""
  enc2utf8(x)
}

# Helper: light boilerplate removal (optional - keep conservative)
boilerplate <- c(
  "we will",
  "our hospital will",
  "we are committed to",
  "continue to",
  "focus on"
)

remove_boilerplate <- function(x, patterns = boilerplate) {
  x <- to_utf8(x)
  for (p in patterns) {
    x <- stringr::str_replace_all(x, regex(p, ignore_case = TRUE), "")
  }
  stringr::str_squish(x)
}

# Helper: heading weighting
weight_heading <- function(heading, w = 2) {
  heading <- str_squish(heading)
  if (heading == "") return("")
  paste(rep(heading, w), collapse = " — ")
}

df <- df_raw %>%
  mutate(
    fac      = .data[[COL_FAC]],
    hospital = .data[[COL_HOSPITAL]],
    hosp_type = .data[[COL_TYPE]],
    heading  = to_utf8(.data[[COL_HEADING]]),
    desc     = to_utf8(.data[[COL_DESC]])
  ) %>%
  mutate(
    heading = str_replace_all(heading, "[\r\n\t]", " "),
    desc    = str_replace_all(desc,    "[\r\n\t]", " "),
    heading = str_squish(heading),
    desc    = str_squish(desc),
    desc    = remove_boilerplate(desc),
    # Truncate very long descriptions to reduce multi-topic contamination
    desc    = ifelse(nchar(desc) > MAX_DESC_CHARS, substr(desc, 1, MAX_DESC_CHARS), desc),
    # Build full_text with heading dominance
    heading_w = vapply(heading, weight_heading, character(1), w = HEADING_WEIGHT),

# amended to just use headings.
    
     full_text = ifelse(desc != "",
                       paste(heading_w, desc, sep = " — "),
                      heading_w),
   full_text = str_squish(full_text),
   # full_text=heading,
     #Flags for diagnostics

    heading_word_count = str_count(heading, "\\S+"),
    flag_generic = heading_word_count <= 2,
    desc_length = nchar(desc),
    flag_long = desc_length > 1000
  ) %>%
  select(
    fac, hospital, hosp_type, heading, desc, full_text,
    flag_generic, flag_long, heading_word_count, desc_length
  )

# Readiness checks
if (any(is.na(df$full_text)) || any(df$full_text == "")) {
  bad <- which(is.na(df$full_text) | df$full_text == "")
  stop("Empty full_text rows found at indices: ", paste(head(bad, 20), collapse = ", "))
}

message("Prep complete. Summary of full_text length:")
print(summary(nchar(df$full_text)))

# Save prepared data (always)
saveRDS(df, file.path(OUTPUT_DIR, "df_prepared.rds"))
readr::write_csv(df, file.path(OUTPUT_DIR, "df_prepared.csv"))

# =========================
# SECTION 4 — PYTHON / RETICULATE SETUP
# rewritten
# =========================
# =========================
# SECTION 4 — PYTHON / RETICULATE SETUP (ROBUST / RE-RUN SAFE*)
# =========================
# *Re-run safe IF you start from a fresh R session.
#  - If Python is already initialized in the current R session, you must restart R.
#  - In RStudio: Session -> Restart R
#
# Why: reticulate can only initialize Python once per session.

message("SECTION 4: Python/reticulate setup...")

# 4.0 Prevent reticulate auto-provisioning (uv / py_require surprises)
Sys.setenv(RETICULATE_AUTOCONFIGURE = "FALSE")

if (!requireNamespace("reticulate", quietly = TRUE)) install.packages("reticulate")
library(reticulate)

# 4.1 If Python is already initialized, stop with clear instruction
#     (Reticulate cannot switch interpreters mid-session.)
if (reticulate::py_available(initialize = FALSE)) {
  message("\nPython is already initialized in this R session.")
  message("You must restart R before running Section 4 again.")
  message("In RStudio: Session -> Restart R")
  stop("Restart R and rerun from Section 4.")
}

# 4.2 Locate conda
conda_bin <- tryCatch(reticulate::conda_binary(), error = function(e) NULL)
if (is.null(conda_bin) || conda_bin == "") {
  stop("Conda not detected by reticulate. Ensure Miniconda/Anaconda is installed and visible to R.")
}
message("Conda binary: ", conda_bin)

# 4.3 Ensure env exists (create only if missing)
envs <- reticulate::conda_list()
if (!(CONDA_ENV_NAME %in% envs$name)) {
  message("Creating conda env: ", CONDA_ENV_NAME)
  reticulate::conda_create(CONDA_ENV_NAME, packages = c("python=3.10"), channel = "conda-forge")
}

# 4.4 Force the env's Python interpreter for this session (critical ordering)
py_path <- reticulate::conda_python(CONDA_ENV_NAME)
message("Conda env python: ", py_path)
if (!file.exists(py_path)) stop("Python not found at: ", py_path)

reticulate::use_python(py_path, required = TRUE)

# 4.5 Now it is safe to initialize/inspect Python
cfg <- reticulate::py_config()
print(cfg)

# 4.6 Install required Python packages (conda-first for stability on Windows)
#     We test imports first to avoid reinstalling every run.
py_ok_numpy <- FALSE
py_ok_st    <- FALSE

try({ import("numpy", delay_load = FALSE); py_ok_numpy <- TRUE }, silent = TRUE)
try({ import("sentence_transformers", delay_load = FALSE); py_ok_st <- TRUE }, silent = TRUE)

if (!py_ok_numpy) {
  message("Installing numpy + scikit-learn via conda-forge...")
  reticulate::conda_install(CONDA_ENV_NAME, packages = c("numpy", "scikit-learn"), channel = "conda-forge")
}

# sentence-transformers requires torch; install torch CPU via conda-forge if not present
# We detect torch import separately.
py_ok_torch <- FALSE
try({ import("torch", delay_load = FALSE); py_ok_torch <- TRUE }, silent = TRUE)

if (!py_ok_torch) {
  message("Installing pytorch (CPU) via conda-forge...")
  reticulate::conda_install(CONDA_ENV_NAME, packages = c("pytorch"), channel = "conda-forge")
}

if (!py_ok_st) {
  message("Installing sentence-transformers via pip...")
  reticulate::py_install("sentence-transformers", envname = CONDA_ENV_NAME, pip = TRUE)
}

# 4.7 Verify imports (hard fail if not working)
np <- import("numpy", delay_load = FALSE)
st <- import("sentence_transformers", delay_load = FALSE)
torch <- import("torch", delay_load = FALSE)

message("Python package check OK:")
message("  numpy:  ", np$`__version__`)
message("  torch:  ", torch$`__version__`)


# =========================
# SECTION 5 — EMBEDDINGS
# =========================
# SECTION 5 — EMBEDDINGS
# =========================
# SECTION 5 — EMBEDDINGS (RETICULATE-SAFE)
# =========================

# =========================
# SECTION 5 — EMBEDDINGS (ROBUST NUMPY -> R MATRIX CONVERSION)
# =========================

message("SECTION 5: Generating embeddings (SentenceTransformers)...")

# Preconditions
stopifnot(exists("df"))
stopifnot("full_text" %in% names(df))
df$full_text <- as.character(df$full_text)
stopifnot(!any(is.na(df$full_text)))
stopifnot(!any(df$full_text == ""))

# Import (Python must already be pinned by Section 4)
st <- reticulate::import("sentence_transformers", delay_load = FALSE)
np <- reticulate::import("numpy", delay_load = FALSE)

SentenceTransformer <- st$SentenceTransformer
model <- SentenceTransformer(ST_MODEL)

# Encode -> numpy.ndarray
emb_py <- model$encode(
  df$full_text,
  normalize_embeddings = TRUE,
  show_progress_bar = TRUE
)

# Ensure float64 on Python side (helps conversion and numeric stability)
emb_py <- np$array(emb_py, dtype = "float64")

# ---- Conversion helper: always returns an R numeric matrix ----
as_numeric_matrix <- function(x_py) {
  
  # Attempt 1: direct py_to_r
  x_r <- tryCatch(reticulate::py_to_r(x_py), error = function(e) NULL)
  
  if (!is.null(x_r)) {
    x_m <- tryCatch(as.matrix(x_r), error = function(e) NULL)
    if (!is.null(x_m) && is.matrix(x_m) && suppressWarnings(is.numeric(x_m))) {
      storage.mode(x_m) <- "double"
      return(x_m)
    }
  }
  
  # Attempt 2 (guaranteed): tolist() -> rbind -> matrix
  # This is slower but extremely reliable.
  x_list <- x_py$tolist()                 # Python list-of-lists
  x_list_r <- reticulate::py_to_r(x_list) # now an R list
  x_m <- do.call(rbind, lapply(x_list_r, unlist, use.names = FALSE))
  x_m <- as.matrix(x_m)
  storage.mode(x_m) <- "double"
  x_m
}

emb_mat <- as_numeric_matrix(emb_py)

# Validation
stopifnot(is.matrix(emb_mat))
stopifnot(is.numeric(emb_mat))
stopifnot(!any(is.na(emb_mat)))
stopifnot(nrow(emb_mat) == nrow(df))

message("Embeddings created. Dim: ", paste(dim(emb_mat), collapse = " x "))

# Optional QA: norms should be ~1 (because normalize_embeddings=TRUE)
row_norms <- sqrt(rowSums(emb_mat^2))
message("Embedding row-norm summary (should be ~1):")
print(summary(row_norms))

# Save embeddings
saveRDS(emb_mat, file.path(OUTPUT_DIR, "embeddings_allMiniLM_L6_v2.rds"))


# =========================
# SECTION 6 — HDBSCAN
# =========================
# HDBSCAN in R uses Euclidean distances; with normalized embeddings this is workable.
# Alternative: use cosine distance; we can add later if needed.

message("SECTION 6: Running HDBSCAN...")

set.seed(123)
hdb <- dbscan::hdbscan(emb_mat, minPts = HDBSCAN_MINPTS)

df$cluster <- hdb$cluster
df$cluster_prob <- hdb$membership_prob
print(HDBSCAN_MINPTS)
message("Clusters found (excluding 0/noise): ", length(setdiff(unique(df$cluster), 0)))
message("Noise proportion: ", mean(df$cluster == 0))

saveRDS(hdb, file.path(OUTPUT_DIR, "hdbscan_model.rds"))
saveRDS(df, file.path(OUTPUT_DIR, "df_with_clusters.rds"))
readr::write_csv(df, file.path(OUTPUT_DIR, "df_with_clusters.csv"))

# =========================
# SECTION 7 — SUMMARIES (for validation + reporting)
# =========================

message("SECTION 7: Creating summaries...")

# 7.1 Cluster size summary
cluster_sizes <- df %>%
  count(cluster, sort = TRUE) %>%
  mutate(pct = n / sum(n))

readr::write_csv(cluster_sizes, file.path(OUTPUT_DIR, "cluster_sizes.csv"))

# 7.2 Hospitals per cluster (coverage)
cluster_coverage <- df %>%
  filter(cluster != 0) %>%
  group_by(cluster) %>%
  summarise(
    directions = n(),
    hospitals = n_distinct(fac),
    .groups = "drop"
  ) %>%
  arrange(desc(hospitals), desc(directions))

readr::write_csv(cluster_coverage, file.path(OUTPUT_DIR, "cluster_coverage.csv"))

# 7.3 Theme distribution by hospital type
by_type <- df %>%
  group_by(hosp_type, cluster) %>%
  summarise(n = n(), .groups = "drop") %>%
  group_by(hosp_type) %>%
  mutate(pct_within_type = n / sum(n)) %>%
  arrange(hosp_type, desc(n))

readr::write_csv(by_type, file.path(OUTPUT_DIR, "cluster_by_hospital_type.csv"))

# =========================
# SECTION 8 — EXEMPLARS (for LLM labeling later)
# =========================
# Provide top examples per cluster using membership probability.

message("SECTION 8: Creating exemplars...")

exemplars <- df %>%
  filter(cluster != 0) %>%
  arrange(cluster, desc(cluster_prob)) %>%
  group_by(cluster) %>%
  slice_head(n = 15) %>%
  ungroup() %>%
  select(cluster, cluster_prob, fac, hospital, hosp_type, heading, desc, full_text)

readr::write_csv(exemplars, file.path(OUTPUT_DIR, "cluster_exemplars_top15.csv"))

# =========================
# SECTION 9 — QUICK QA OUTPUTS
# =========================

message("SECTION 9: QA checks...")

qa <- list(
  n_rows = nrow(df),
  n_unique_hospitals = n_distinct(df$fac),
  n_clusters_ex_noise = length(setdiff(unique(df$cluster), 0)),
  noise_pct = mean(df$cluster == 0),
  generic_heading_pct = mean(df$flag_generic),
  long_desc_pct = mean(df$flag_long)
)

print(qa)

sink(file.path(OUTPUT_DIR, "run_summary.txt"))
print(qa)
cat("\nCluster sizes:\n")
print(cluster_sizes)
sink()

message("\nDONE. Outputs written to: ", OUTPUT_DIR)

###############################################################################
# END OF SCRIPT
###############################################################################
