# Sourced by machine_<N>.sh: turns ARMS x MODELS into the config sets of config/htan_ablation/
# (<model>/<arm>) that scripts/run_htan_cohort.sh runs, in order: every arm of the first model,
# then the next model. Make the configs with scripts/make_ablation_configs.py.
#   ARMS    ablation arms (default: rna_vision = RNA only and atac_vision = ATAC only, plots shown;
#           finished rna_vision tasks are skipped, so only its failed / missing ones run again)
#   MODELS  model sets (default: Opus 5.5 first, then the other models in the main-run order)
ARMS=${ARMS:-rna_vision atac_vision}
_models=${MODELS:-opus-5-5 gpt-6-1-terra glm-5-3-flash muse-spark-open muse-glimmer-30b gpt-6-2-sol kimi-k3-1-pro gemini-4-argon gemma-4-31b-it grok-4-7 opus-4-6-reruns}
_sets=""
for _m in $_models; do for _a in $ARMS; do _sets="$_sets $_m/$_a"; done; done
export MODELS="${_sets# }"
export CONFIG_ROOT=config/htan_ablation
export SESSION_PREFIX=abl                      # tmux sessions abl_<cohort>, beside any htan_<cohort>
# drop each finished run's checkpoints/ (~7 GB); PRUNE_CHECKPOINTS=0 keeps them
export PRUNE_CHECKPOINTS=${PRUNE_CHECKPOINTS:-1}
