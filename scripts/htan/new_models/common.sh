# Sourced by machine_<N>.sh. sets_for <cohort> prints the config sets that cohort's session runs, in
# order: the unfinished ATAC-only runs of the first 7 models, re-runs (config/htan_reruns/<cohort>/, if any: crashed tasks, tasks hit by the slow marker-peak and inferCNV tools), the main benchmark for
# every new model, then the ablation arms (ARMS) for every new model.
#   MODELS  model sets (default: gemini-4-argon gemma-4-31b-it grok-4-7 opus-4-6-reruns)
#   ARMS    ablation arms (default: rna_vision atac_vision; ARMS=none runs the main benchmark only)
#   RERUNS  0 skips the re-runs
_models=${MODELS:-gemini-4-argon gemma-4-31b-it grok-4-7 opus-4-6-reruns}
ARMS=${ARMS:-rna_vision atac_vision}
# The ATAC-only arm of the first 7 models was stopped before it finished; its remaining tasks run first
# (finished ones are skipped). PENDING_ABLATION= (empty) skips them.
PENDING_ABLATION=${PENDING_ABLATION-opus-5-5 gpt-6-1-terra glm-5-3-flash muse-spark-open muse-glimmer-30b gpt-6-2-sol kimi-k3-1-pro}
sets_for() {
    local c=$1 s="" m a
    for m in $PENDING_ABLATION; do s="$s htan_ablation/$m/atac_vision"; done
    if [ "${RERUNS:-1}" != 0 ] && ls "$R/../config/htan_reruns/$c/"*.yaml >/dev/null 2>&1; then s="$s htan_reruns"; fi
    for m in $_models; do s="$s htan/$m"; done
    if [ "$ARMS" != none ]; then
        for m in $_models; do for a in $ARMS; do s="$s htan_ablation/$m/$a"; done; done
    fi
    echo "${s# }"
}
export CONFIG_ROOT=config                      # sets are paths under config/: htan/<model>, htan_ablation/<model>/<arm>
export SESSION_PREFIX=new                      # tmux sessions new_<cohort>
# drop each finished run's checkpoints/ (~7 GB); PRUNE_CHECKPOINTS=0 keeps them
export PRUNE_CHECKPOINTS=${PRUNE_CHECKPOINTS:-1}
