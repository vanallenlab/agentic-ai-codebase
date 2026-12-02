#!/usr/bin/env bash
# New models (Gemini 4 Argon, Gemma 4 31B, Grok 4.7) and the Opus 4.6 rerun, machine 2 of 5: cohorts coadread + mm
# (same split and worker memory caps as scripts/htan/machine_2.sh), each in tmux session new_<cohort>.
# Each session first runs the unfinished ATAC-only tasks of the first 7 models and the re-runs
# (config/htan_reruns/), then the main benchmark for the four model sets, then their ablation arms
# (RNA only, ATAC only). It first waits for that cohort's ablation session (abl_<cohort>) to finish,
# so it can be started while the ablation is still running. Finished tasks are skipped; re-running resumes.
#   DRY_RUN=1 bash scripts/htan/new_models/machine_2.sh        # pre-flight checks only
#   ARMS=none bash scripts/htan/new_models/machine_2.sh        # main benchmark only
# LANES: sessions per cohort that share its tasks (new_<cohort>, new_<cohort>_l2), each worker booking its
# memory cap from one budget for the machine (RAM - 12 GB), so they never add up to more than the RAM.
# Each cohort's first lane always fits beside the other cohort's; further lanes use what is left.
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd); R=$(cd "$D/../.." && pwd)
source "$D/common.sh"
MODELS="$(sets_for coadread)" LANES=1 WAIT_FOR_SESSION=abl_coadread M3A_WORKER_MEMORY=64g M3A_WORKER_CPUS=7 bash "$R/run_htan_cohort.sh" coadread || echo "!! $? from that cohort"
MODELS="$(sets_for mm)" LANES=2 WAIT_FOR_SESSION=abl_mm M3A_WORKER_MEMORY=24g M3A_WORKER_CPUS=7 bash "$R/run_htan_cohort.sh" mm || echo "!! $? from that cohort"
