#!/usr/bin/env bash
# Ablation, machine 5 of 5: cohorts ucec + hgsoc (same split and worker memory caps as
# scripts/htan/machine_5.sh), each in its own tmux session (abl_<cohort>). Each session runs the
# ablation arms (ARMS=, default rna_vision atac_vision) for every model (MODELS=, default all, Opus 5.5 first),
# one task after another; finished tasks are skipped, so re-running resumes. See README.md here.
#   DRY_RUN=1 bash scripts/htan/ablation/machine_5.sh      # pre-flight checks only
#   MODELS=opus-5-5 bash scripts/htan/ablation/machine_5.sh # Opus 5.5 only
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$D/../..
source "$D/common.sh"
M3A_WORKER_MEMORY=24g M3A_WORKER_CPUS=7 bash "$R/run_htan_cohort.sh" ucec || echo "!! $? from that cohort"
M3A_WORKER_MEMORY=24g M3A_WORKER_CPUS=7 bash "$R/run_htan_cohort.sh" hgsoc || echo "!! $? from that cohort"
