# HTAN ablation runs

Same 5-machine layout as `scripts/htan/` (README there for creating and setting up the VMs).
Each `machine_<N>.sh` starts two cohorts in tmux sessions `abl_<cohort>`; each session runs the
ablation arms for every model, one task after another: all of Opus 5.5 first, then
gpt-6-1-terra, glm-5-3-flash, muse-spark-open, muse-glimmer-30b, gpt-6-2-sol, kimi-k3-1-pro.

| Machine | Cohorts | Worker memory caps |
|---|---|---|
| 1 | brca + gbm | 80g + 24g |
| 2 | coadread + mm | 64g + 24g |
| 3 | paad + cesc | 56g + 24g |
| 4 | hnsc + skcm | 24g + 24g |
| 5 | ucec + hgsoc | 24g + 24g |

On each machine:

    git pull                                              # this branch
    DRY_RUN=1 bash scripts/htan/ablation/machine_<N>.sh   # pre-flight of every task
    bash scripts/htan/ablation/machine_<N>.sh
    tmux ls; tmux attach -t abl_<cohort>

Options (environment variables):
- `ARMS="rna_vision atac_vision"` (default) picks the arms, run per model in that order; the configs must exist
  (`python scripts/make_ablation_configs.py --models all --arms <arm>`). Arms:
  `{multiome,rna,atac}_{vision,text}`. The main benchmark runs are the multiome_vision baseline.
- `MODELS="opus-5-5"` runs only those models, in that order.
- `ONLY=` / `SKIP=` / `PRUNE_CHECKPOINTS=` / `UPLOAD_TO=` / `MIN_FREE_GB=` as in `scripts/run_htan_cohort.sh`.

Finished tasks get `output/htan_ablation/<model>/<arm>/<cohort>/<task>/DONE` and are skipped on a re-run.
With `UPLOAD_TO=gs://m3a-runs-storage/htan` (in `~/.bashrc`, as for the main runs) the pointer files go
to `output/htan_ablation/...` in the bucket and the run folders to `agent-runs/<id>/`, as before.
