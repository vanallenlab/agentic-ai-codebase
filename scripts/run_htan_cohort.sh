#!/usr/bin/env bash
# =============================================================================
# Run every HTAN task of one cancer type, for every model, one after another, in a tmux session.
#
#   bash scripts/run_htan_cohort.sh COHORT            # e.g. cesc; or scripts/htan/run_cesc.sh
#   DRY_RUN=1 bash scripts/run_htan_cohort.sh cesc     # pre-flight checks of every task, no runs
#   ONLY="celltype_annotation molecular_pik3ca" bash scripts/run_htan_cohort.sh cesc
#   SKIP="pancancer_clinical_survival" bash scripts/run_htan_cohort.sh cesc
#   MODELS="gpt-6-1-terra glm-5-3-flash" bash scripts/run_htan_cohort.sh cesc   # a subset of the models
#   LANES=2 bash scripts/run_htan_cohort.sh cesc       # two sessions sharing the tasks (see "lanes" below)
#
# MODELS picks the config sets config/htan/<model>/<COHORT>/*.yaml, run in the order given; the
# default is every set below (DEFAULT_MODELS). MODEL_DIR=<one set> still works and means MODELS=<that set>.
# Make more sets with scripts/make_model_configs.py.
# CONFIG_ROOT (default config/htan) is the folder holding the sets; the ablation arms are sets of
# config/htan_ablation/<model>/, e.g. CONFIG_ROOT=config/htan_ablation/opus-5-5 MODELS=rna_vision
# (scripts/htan/ablation/machine_<N>.sh). SESSION_PREFIX (default htan) names the tmux session.
# WAIT_FOR_SESSION=<tmux session>: the new session first waits until that session's loop has
# finished (its "press Enter to close" line), so two cohorts never share the memory of one machine.
#
# Each task goes through scripts/run_htan_task.sh (pre-flight checks, leakage guard, one
# isolated worker container). Runs are sequential because each worker may use up to 24 GB.
#
# Re-running the script is safe: a task that finished is marked with
# <output_base_dir>/DONE (output/<model>/<cohort>/<task>/DONE; DONE_rerun_<tag> for a config with
# rerun_tag, see config/htan_reruns/README.md) and skipped. A task that failed is
# retried on the next start. A model whose API key / model check fails is skipped (the other
# models still run). The loop stops (instead of failing every task) when the runs disk has less
# than MIN_FREE_GB (default 60) free.
# Ctrl-c in the session stops the current task cleanly (results are saved) and does not
# start the next one.
#
# Per machine you need: this repo, uv, Docker (the image is pulled
# on first use; `docker login ghcr.io` first), the cohort's data under DATA_MNT/htan_datasets,
# and the model providers' keys exported in ~/.bashrc: ANTHROPIC_API_KEY (Claude), OPENAI_API_KEY
# (GPT) and OPENROUTER_API_KEY (open-weight models), plus NCBI_API_KEY / WANDB_API_KEY if used.
# Memory: the worker container is capped at 24 GB (leakage_guard.yaml). BRCA (~41 GB of data),
# COADREAD (~33 GB) and PAAD (~28 GB) need a bigger machine: M3A_WORKER_MEMORY=<~1.6x data>g.
# Disk: ~20 GB per finished run in RUNS (checkpoints/ ~7 GB of it). PRUNE_CHECKPOINTS=1 deletes
# a run's checkpoints/ folder when its task ends (before any upload).
# UPLOAD_TO=gs://<bucket>/<prefix> (env or `export UPLOAD_TO=...` in ~/.bashrc) uploads each run
# folder when its task ends (done, failed or stopped) with scripts/htan/upload_run.sh and deletes
# the local copy once the upload is verified, so the disk never fills up.
# =============================================================================
set -euo pipefail

# Claude first (already done on the 5 machines, so skipped), then the cheaper / faster models.
DEFAULT_MODELS="opus-5-5 gpt-6-1-terra glm-5-3-flash muse-spark-open muse-glimmer-30b gpt-6-2-sol kimi-k3-1-pro gemini-4-argon gemma-4-31b-it grok-4-7 opus-4-6-reruns"

COHORT=${1:?usage: run_htan_cohort.sh COHORT  (brca cesc coadread gbm hgsoc hnsc mm paad skcm ucec)}
REPO=$(cd "$(dirname "$0")/.." && pwd)
MODELS=${MODELS:-${MODEL_DIR:-$DEFAULT_MODELS}}
RUNS_DIR=${RUNS:-$HOME/agent-runs}
MIN_FREE_GB=${MIN_FREE_GB:-60}
cd "$REPO"

CONFIG_ROOT=${CONFIG_ROOT:-config/htan}
CONFIG_ROOT=${CONFIG_ROOT%/}
cfg_dir() { echo "$CONFIG_ROOT/$1/$COHORT"; }
# Tasks of one model: every config of the cohort, filtered by ONLY / SKIP (task names without .yaml).
tasks_of() {
    local f t
    for f in "$(cfg_dir "$1")"/*.yaml; do
        [ -e "$f" ] || continue
        t=$(basename "$f" .yaml)
        if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $t "* ]]; then continue; fi
        if [[ " ${SKIP:-} " == *" $t "* ]]; then continue; fi
        echo "$t"
    done
}
# A task's output folder is its config's output_base_dir (output/<model>/<cohort>/<task>/).
out_dir() { sed -n 's/^output_base_dir: *//p' "$(cfg_dir "$1")/$2.yaml" | sed 's:/*$::'; }
# A re-run config (config/htan_reruns/) with `rerun_tag: <tag>` re-runs a task that already has a DONE
# marker; it is marked done with its own DONE_rerun_<tag>, so the original DONE stays as it was.
done_marker() {
    local tag; tag=$(sed -n 's/^rerun_tag: *//p' "$(cfg_dir "$1")/$2.yaml" | tr -dc 'A-Za-z0-9_-')
    echo "$(out_dir "$1" "$2")/DONE${tag:+_rerun_$tag}"
}
free_gb() { mkdir -p "$RUNS_DIR"; df -BG --output=avail "$RUNS_DIR" | tail -1 | tr -dc 0-9; }
[ -n "${UPLOAD_TO:-}" ] || UPLOAD_TO=$(sed -n 's/^export UPLOAD_TO=//p' ~/.bashrc 2>/dev/null | tail -1 | tr -d "\"'")
UPLOAD_TO=${UPLOAD_TO%/}
# The bucket must be writable before hours of runs depend on it.
check_upload() {
    [ -n "$UPLOAD_TO" ] || return 0
    [[ "$UPLOAD_TO" == gs://* ]] || { echo "UPLOAD_TO must look like gs://<bucket>/<prefix>"; return 1; }
    command -v gcloud >/dev/null || { echo "UPLOAD_TO is set but gcloud is not installed"; return 1; }
    local probe; probe="$UPLOAD_TO/.write_test_$(hostname)_$$"
    if echo ok | gcloud storage cp -q - "$probe" >/dev/null 2>&1 && gcloud storage rm -q "$probe" >/dev/null 2>&1; then
        echo "upload OK: finished runs go to $UPLOAD_TO/ and are deleted locally"
    else
        echo "cannot write to $UPLOAD_TO (does the bucket exist? does this VM's service account have write access?)"; return 1
    fi
}
# The run that just ended is the task's newest pointer file. With PRUNE_CHECKPOINTS=1 its
# checkpoints/ go first (whether it finished, failed or was stopped: a retry starts a new run and
# never reads them), then with UPLOAD_TO it is uploaded and the local copy deleted.
finish_last() {
    local p rd; p=$(ls -t "$(out_dir "$1" "$2")"/run_*.json 2>/dev/null | head -1 || true)
    [ -n "$p" ] || return 0
    if [ "${PRUNE_CHECKPOINTS:-0}" = 1 ]; then
        rd=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['run_dir'])" "$p" 2>/dev/null || true)
        [ -n "$rd" ] && [ -d "$rd/checkpoints" ] && rm -rf "$rd/checkpoints" && echo "pruned $rd/checkpoints"
    fi
    [ -n "$UPLOAD_TO" ] || return 0
    PRUNE_CHECKPOINTS=0 bash scripts/htan/upload_run.sh "$p" "$UPLOAD_TO" || echo "!! upload failed for $1 / $2; local copy kept"
}

# --- lanes: several sessions per cohort (LANES=N), sharing the machine's memory safely ---------
# A lane claims a task with a lock directory (logs/locks/<task output folder>), so two lanes never run
# the same task; a lock whose session is gone (crash, reboot, tmux kill) is taken over. Before its
# worker starts, a lane reserves the worker's memory cap (M3A_WORKER_MEMORY, default 24g) from one
# budget for the whole machine (MEMORY_BUDGET_GB, default: RAM - 12 GB for the harnesses and the OS)
# and waits while it does not fit, so the caps of the workers running at once never add up to more
# than the machine has: no lane can get a run killed for memory, whatever the other lanes do. It also
# waits until the runs disk has DISK_PER_RUN_GB (default 100) free for every run going on at once.
LOCKS=logs/locks
alive() { tmux has-session -t "=$1" 2>/dev/null; }
claim() {   # claim <model> <task>: 0 = ours now, 1 = another live lane has it
    local d; d="$LOCKS/$(out_dir "$1" "$2" | tr '/' '_')"; mkdir -p "$LOCKS"
    if ! mkdir "$d" 2>/dev/null; then
        local owner; owner=$(cat "$d/owner" 2>/dev/null || true)
        # a live owner keeps it (also a task that failed in this pass: it is retried on the next start)
        if [ -n "$owner" ] && [ "$owner" != "$SESSION" ] && alive "$owner"; then return 1; fi
        rm -rf "$d"; mkdir "$d" 2>/dev/null || return 1
    fi
    echo "$SESSION" > "$d/owner"
}
release() { rm -rf "$LOCKS/$(out_dir "$1" "$2" | tr '/' '_')"; }
cap_gb() { local m=${M3A_WORKER_MEMORY:-24g}; m=${m%[gG]}; echo "${m%.*}"; }
budget_gb() {
    [ -n "${MEMORY_BUDGET_GB:-}" ] && { echo "$MEMORY_BUDGET_GB"; return; }
    echo $(( $(awk '/^MemTotal/ {print int($2/1048576)}' /proc/meminfo) - 12 ))
}
# reserve_memory: wait until this lane's cap fits the machine budget, then book it (logs/locks/memory).
# Waiting lanes are served in arrival order (logs/locks/memory_queue) among those whose worker fits:
# a lane needing a big worker is not starved by lanes that keep booking small ones, and a lane that
# cannot fit yet does not hold up smaller ones that can.
reserve_memory() {
    local need total r waited=0; need=$(cap_gb); total=$(budget_gb); mkdir -p "$LOCKS"
    if [ "$need" -gt "$total" ]; then echo "!! worker cap ${need}g is above the memory budget ${total}g"; return 1; fi
    while :; do
        r=$( (flock 9
            touch "$LOCKS/memory" "$LOCKS/memory_queue"
            # forget sessions that are gone, and this session's own old booking
            awk -v me="$SESSION" '$1 != me' "$LOCKS/memory" | while read -r s g; do alive "$s" && echo "$s $g"; done > "$LOCKS/m.new"
            mv "$LOCKS/m.new" "$LOCKS/memory"
            while read -r s t n; do alive "$s" && echo "$s $t $n"; done < "$LOCKS/memory_queue" > "$LOCKS/q.new"
            mv "$LOCKS/q.new" "$LOCKS/memory_queue"
            grep -q "^$SESSION " "$LOCKS/memory_queue" || echo "$SESSION $(date +%s%N) $need" >> "$LOCKS/memory_queue"
            u=$(awk '{s+=$2} END {print s+0}' "$LOCKS/memory")
            # an older waiting lane goes first if its worker fits now (one that cannot fit does not block)
            mine=$(awk -v me="$SESSION" '$1 == me {print $2}' "$LOCKS/memory_queue")
            ahead=$(awk -v t="$mine" -v u="$u" -v tot="$total" '$2 < t && u + $3 <= tot' "$LOCKS/memory_queue" | wc -l)
            # and the disk must hold DISK_PER_RUN_GB (default 100) for every run going on at once
            nrun=$(( $(wc -l < "$LOCKS/memory") + 1 ))
            if [ "$ahead" = 0 ] && [ $((u + need)) -le "$total" ] && [ "$(free_gb)" -ge $((nrun * ${DISK_PER_RUN_GB:-100})) ]; then
                echo "$SESSION $need" >> "$LOCKS/memory"
                awk -v me="$SESSION" '$1 != me' "$LOCKS/memory_queue" > "$LOCKS/q.new"; mv "$LOCKS/q.new" "$LOCKS/memory_queue"
                echo ok
            else echo "$u"; fi
        ) 9>"$LOCKS/memory.lock")
        [ "$r" = ok ] && return 0
        if [ "$STOP" = 1 ]; then leave_queue; return 1; fi
        [ "$waited" = 0 ] && echo "waiting: ${need}g of worker memory needed, ${r}g of ${total}g booked by other lanes ($(free_gb) GB disk free; ${DISK_PER_RUN_GB:-100} GB per run), or another lane is first in line ($(date '+%T'))"
        waited=1; sleep 20
    done
}
leave_queue() {
    ( flock 9; touch "$LOCKS/memory_queue"; awk -v me="$SESSION" '$1 != me' "$LOCKS/memory_queue" > "$LOCKS/q.new" && mv "$LOCKS/q.new" "$LOCKS/memory_queue" ) 9>"$LOCKS/memory.lock"
}
release_memory() {
    ( flock 9; touch "$LOCKS/memory"; awk -v me="$SESSION" '$1 != me' "$LOCKS/memory" > "$LOCKS/m.new" && mv "$LOCKS/m.new" "$LOCKS/memory" ) 9>"$LOCKS/memory.lock"
}

# Check the model sets up front: a typo in MODELS should fail now, not hours later.
total=0; todo=0
for m in $MODELS; do
    [ -d "$(cfg_dir "$m")" ] || { echo "no configs in $(cfg_dir "$m") (sets: $(ls -d "$CONFIG_ROOT"/*/ | xargs -n1 basename | tr '\n' ' '))"; exit 1; }
    for t in $(tasks_of "$m"); do
        total=$((total + 1)); [ -f "$(done_marker "$m" "$t")" ] || todo=$((todo + 1))
    done
done
[ "$total" -gt 0 ] || { echo "no tasks selected"; exit 1; }

if [ "${DRY_RUN:-0}" = 1 ]; then
    fail=0
    check_upload || fail=1
    for m in $MODELS; do
        for t in $(tasks_of "$m"); do
            if [ -f "$(done_marker "$m" "$t")" ]; then echo "== $m / $t: already done"; continue; fi
            DRY_RUN=1 bash scripts/run_htan_task.sh "$(cfg_dir "$m")/$t.yaml" || { echo "!! $m / $t: pre-flight FAILED"; fail=1; }
        done
    done
    exit $fail
fi

# --- inside the tmux session: the loop itself -------------------------------------
if [ "${_IN_SESSION:-0}" = 1 ]; then
    eval "$(grep -E '^export (ANTHROPIC_API_KEY|OPENAI_API_KEY|OPENROUTER_API_KEY|NCBI_API_KEY|WANDB_API_KEY)=' ~/.bashrc || true)"
    export PATH="$HOME/.local/bin:$PATH"
    if [ -n "${WAIT_FOR_SESSION:-}" ]; then
        echo "waiting for tmux session $WAIT_FOR_SESSION to finish (checked every 5 min; Ctrl-c to give up)"
        while tmux has-session -t "$WAIT_FOR_SESSION" 2>/dev/null \
              && ! tmux capture-pane -p -t "$WAIT_FOR_SESSION" -S -30 | grep -q "press Enter to close"; do
            sleep 300
        done
        echo "$WAIT_FOR_SESSION has finished ($(date '+%F %T')), starting"
    fi
    STOP=0
    trap 'STOP=1' INT          # Ctrl-c reaches the run (it saves and exits); we then stop the loop
    TAG=${SESSION_PREFIX:-htan}; [ "$TAG" = htan ] && TAG= || TAG=${TAG}_
    SUMMARY=logs/${TAG}cohort_${COHORT}${LANE_TAG:-}_$(date +%Y%m%d_%H%M%S).tsv
    mkdir -p logs; printf "model\ttask\tstatus\tminutes\n" > "$SUMMARY"
    if ! check_upload; then echo "fix UPLOAD_TO (or unset it) and start again"; echo "press Enter to close"; read -r; exit 1; fi
    for m in $MODELS; do
        mapfile -t TASKS < <(tasks_of "$m")
        pending=()
        for t in "${TASKS[@]}"; do [ -f "$(done_marker "$m" "$t")" ] || pending+=("$t"); done
        if [ ${#pending[@]} = 0 ]; then echo "== $m: all ${#TASKS[@]} task(s) already done, skipping"; continue; fi
        echo; echo "######## $COHORT / $m: ${#pending[@]} of ${#TASKS[@]} task(s) to run ########"
        # one key / model check per model; a failing provider skips this model, not the whole cohort
        if ! uv run --frozen python -m src.provider_check "$(cfg_dir "$m")/${pending[0]}.yaml"; then
            echo "!! $m: provider check failed, skipping this model"
            printf "%s\t*\tSKIPPED(provider check)\t0\n" "$m" >> "$SUMMARY"; continue
        fi
        for t in "${pending[@]}"; do
            if [ -f "$(done_marker "$m" "$t")" ]; then echo "== $m / $t: already done, skipping"; continue; fi
            if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then
                echo "!! only $(free_gb) GB free on $RUNS_DIR (need $MIN_FREE_GB): stopping. Free space and re-run; finished tasks are skipped."
                printf "%s\t%s\tSTOPPED(disk)\t0\n" "$m" "$t" >> "$SUMMARY"; STOP=1; break
            fi
            if ! claim "$m" "$t"; then echo "== $m / $t: running in another lane, skipping"; continue; fi
            if [ -f "$(done_marker "$m" "$t")" ]; then release "$m" "$t"; continue; fi   # finished meanwhile
            if ! reserve_memory; then release "$m" "$t"; break; fi
            echo; echo "================ $COHORT / $m / $t  ($(date '+%F %T')) [$SESSION] ================"
            start=$(date +%s); rc=0
            FOREGROUND=1 bash scripts/run_htan_task.sh "$(cfg_dir "$m")/$t.yaml" || rc=$?
            release_memory
            mins=$(( ($(date +%s) - start) / 60 ))
            if [ "$STOP" = 1 ]; then
                printf "%s\t%s\tstopped\t%s\n" "$m" "$t" "$mins" >> "$SUMMARY"; echo "stopped by Ctrl-c"
                finish_last "$m" "$t"; release "$m" "$t"; break
            fi
            if [ "$rc" = 0 ]; then
                od=$(out_dir "$m" "$t"); mkdir -p "$od"
                ptr=$(ls -t "$od"/run_*.json 2>/dev/null | head -1 || true)
                echo "${ptr:-}" > "$(done_marker "$m" "$t")"
                printf "%s\t%s\tdone\t%s\n" "$m" "$t" "$mins" >> "$SUMMARY"
                finish_last "$m" "$t"; release "$m" "$t"
            else
                printf "%s\t%s\tFAILED(rc=%s)\t%s\n" "$m" "$t" "$rc" "$mins" >> "$SUMMARY"
                echo "!! $m / $t failed (exit $rc), continuing with the next task"
                finish_last "$m" "$t"
            fi
        done
        [ "$STOP" = 1 ] && break
    done
    echo; echo "== $COHORT finished. Summary ($SUMMARY):"; column -t "$SUMMARY"
    echo "press Enter to close"; read -r
    exit 0
fi

# --- start the tmux session(s) ---------------------------------------------------------
# LANES=N (default 1) starts N sessions for this cohort, <prefix>_<cohort> and <prefix>_<cohort>_l2 ...,
# which share its tasks (see "lanes" above).
SESSION=${SESSION_PREFIX:-htan}_$COHORT
LANES=${LANES:-1}
command -v tmux >/dev/null || { echo "tmux is not installed"; exit 1; }
for lane in $(seq 1 "$LANES"); do
    s=$SESSION; [ "$lane" = 1 ] || s=${SESSION}_l$lane
    tmux has-session -t "=$s" 2>/dev/null && { echo "tmux session $s already exists (tmux attach -t $s)"; exit 1; }
done
echo "$COHORT: $todo of $total task(s) to run in $LANES lane(s), worker cap ${M3A_WORKER_MEMORY:-24g}, machine memory budget $(budget_gb)g, models: $MODELS"
for lane in $(seq 1 "$LANES"); do
    s=$SESSION; tag=""; [ "$lane" = 1 ] || { s=${SESSION}_l$lane; tag=_l$lane; }
    tmux new-session -d -s "$s" \
        "cd '$REPO' && _IN_SESSION=1 SESSION='$s' LANE_TAG='$tag' MEMORY_BUDGET_GB='${MEMORY_BUDGET_GB:-}' DISK_PER_RUN_GB='${DISK_PER_RUN_GB:-}' CONFIG_ROOT='$CONFIG_ROOT' SESSION_PREFIX='${SESSION_PREFIX:-htan}' WAIT_FOR_SESSION='${WAIT_FOR_SESSION:-}' MODELS='$MODELS' ONLY='${ONLY:-}' SKIP='${SKIP:-}' PRUNE_CHECKPOINTS='${PRUNE_CHECKPOINTS:-0}' UPLOAD_TO='$UPLOAD_TO' MIN_FREE_GB='$MIN_FREE_GB' M3A_WORKER_MEMORY='${M3A_WORKER_MEMORY:-}' M3A_WORKER_CPUS='${M3A_WORKER_CPUS:-}' ALLOW_LOW_MEMORY='${ALLOW_LOW_MEMORY:-0}' DATA_MNT='${DATA_MNT:-}' RUNS='${RUNS:-}' DATA_DEV='${DATA_DEV:-}' bash scripts/run_htan_cohort.sh '$COHORT'"
    echo "Started tmux session '$s'."
done
cat <<EOF
  tmux attach -t $SESSION     # watch (other lanes: ${SESSION}_l2 ...); detach with Ctrl-b then d (Ctrl-c stops the current task and that lane)
  ls logs/ | grep -i $COHORT  # per-task logs; logs/*cohort_${COHORT}_*.tsv is the summary of each lane
  cat logs/locks/memory       # worker memory booked by the lanes running now
EOF
