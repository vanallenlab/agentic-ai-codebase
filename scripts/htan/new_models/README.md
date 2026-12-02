# New models: Gemini 4 Argon, Gemma 4 31B, Grok 4.7, and the Opus 4.6 rerun

Same 5-machine layout as `scripts/htan/` and `scripts/htan/ablation/`. Each `machine_<N>.sh` starts
two cohorts in tmux sessions `new_<cohort>`. Each session runs, one task after another:

0. the unfinished ATAC-only runs (`config/htan_ablation/<model>/atac_vision/`) of the first 7 models
   (opus-5-5 ... kimi-k3-1-pro; `PENDING_ABLATION=` skips them);
1. re-runs of crashed tasks and of tasks hit by the slow marker-peak and inferCNV tools (main, RNA-only, ATAC-only), if any (`config/htan_reruns/`, see its README);
2. the main benchmark (`config/htan/<model>/`) for gemini-4-argon, gemma-4-31b-it, grok-4-7, opus-4-6-reruns;
3. the ablation arms (`config/htan_ablation/<model>/{rna_vision,atac_vision}/`) for the same models.

**Lanes.** Each cohort runs in `LANES` sessions (`new_<cohort>`, `new_<cohort>_l2`) that share its tasks:
a lane claims a task with a lock (`logs/locks/`), and before its worker starts it books the worker's memory
cap from one budget for the whole machine (RAM - 12 GB; `MEMORY_BUDGET_GB=`) and waits while it does not
fit, or while the runs disk has less than 100 GB free per run going on (`DISK_PER_RUN_GB=`). The caps of the
workers running at once therefore never exceed the RAM, so no run is killed for memory by another lane.
Lanes per cohort (machine scripts): brca 1 + gbm 1, coadread 1 + mm 2, paad 2 + cesc 2, hnsc 2 + skcm 2,
ucec 2 + hgsoc 2; each cohort's first lane always fits beside the other cohort's, so the extra lanes only
use memory that would otherwise sit idle (W&B: two cohorts used at most 35-69% of the 128 GB, and the
runs spend most of their time waiting for the model's API). `cat logs/locks/memory` shows the bookings.

A session first waits until that cohort's ablation session (`abl_<cohort>`) has finished, so it can be
started while the ablation is still running; it then never shares the machine's memory with it.

    git pull
    DRY_RUN=1 bash scripts/htan/new_models/machine_<N>.sh
    bash scripts/htan/new_models/machine_<N>.sh
    tmux ls; tmux attach -t new_<cohort>        # new_<cohort>_l2: the second lane

Options: `MODELS=` (a subset of the four), `RERUNS=0` (skip the re-runs), `ARMS=` (default `rna_vision atac_vision`; `ARMS=none` = main
benchmark only), and the ones in `scripts/run_htan_cohort.sh`. Finished tasks
(`output/<model>/...` and `output/htan_ablation/<model>/...` DONE markers on the machine) are skipped.
`opus-4-6-reruns` is Opus 4.6 on the current harness with the Opus 5.5 settings (effort medium, adaptive
thinking, prompt caching), output in `output/opus-4-6-reruns/`; the paper's Opus 4.6 runs (`config/htan/opus-4-6/`)
are untouched. Made with `scripts/make_model_configs.py --provider anthropic --model claude-opus-4-6 --dir opus-4-6-reruns`
(needs `ANTHROPIC_API_KEY`). The other three go through OpenRouter (`OPENROUTER_API_KEY`); configs made with
`scripts/make_model_configs.py --provider openrouter --model {google/gemini-4-argon,google/gemma-4-31b-it,x-ai/grok-4.7}`
and `scripts/make_ablation_configs.py --models gemini-4-argon gemma-4-31b-it grok-4-7 opus-4-6-reruns --arms rna_vision atac_vision`.
