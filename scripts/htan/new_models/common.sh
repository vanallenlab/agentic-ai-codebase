# Sourced by machine_<N>.sh: the config sets each cohort session runs, in order: the main benchmark
# for every new model, then the ablation arms (ARMS) for every new model.
#   MODELS  model sets (default: gemini-4-argon gemma-4-31b-it grok-4-7 opus-4-6-reruns)
#   ARMS    ablation arms (default: rna_vision atac_vision; ARMS=none runs the main benchmark only)
_models=${MODELS:-gemini-4-argon gemma-4-31b-it grok-4-7 opus-4-6-reruns}
ARMS=${ARMS:-rna_vision atac_vision}
_sets=""
for _m in $_models; do _sets="$_sets htan/$_m"; done
if [ "$ARMS" != none ]; then
    for _m in $_models; do for _a in $ARMS; do _sets="$_sets htan_ablation/$_m/$_a"; done; done
fi
export MODELS="${_sets# }"
export CONFIG_ROOT=config                      # sets are paths under config/: htan/<model>, htan_ablation/<model>/<arm>
export SESSION_PREFIX=new                      # tmux sessions new_<cohort>
# drop each finished run's checkpoints/ (~7 GB); PRUNE_CHECKPOINTS=0 keeps them
export PRUNE_CHECKPOINTS=${PRUNE_CHECKPOINTS:-1}
