# Running the HTAN cohorts on several machines

(Ablation runs: `ablation/machine_<N>.sh`, see `ablation/README.md`. Gemini 4 Argon, Gemma 4 31B and
Grok 4.7, main runs and ablations: `new_models/machine_<N>.sh`, see `new_models/README.md`.)

Each `machine_<N>.sh` starts two cohorts at once (each cohort: its tasks one after another, in
tmux session `htan_<cohort>`), and each session works through every model set in turn:
opus-5-5, gpt-6-1-terra, glm-5-3-flash, muse-spark-open, muse-glimmer-30b, gpt-6-2-sol, kimi-k3-1-pro.
Finished tasks (`output/<model>/<cohort>/<task>/DONE`) are skipped, so the same command resumes
after a stop, a crash or a reboot. All five are sized for a **16 vCPU / 128 GB** VM (e.g. n2-highmem-16).

| Machine | Cohorts (tasks) | Worker memory caps | Data loaded |
|---|---|---|---|
| 1 | brca (12) + gbm (3) | 80g + 24g | 41 + 2 GB |
| 2 | coadread (12) + mm (3) | 64g + 24g | 33 + 14 GB |
| 3 | paad (11) + cesc (10) | 56g + 24g | 28 + 12 GB |
| 4 | hnsc (13) + skcm (10) | 24g + 24g | 15 + 14 GB |
| 5 | ucec (12) + hgsoc (9) | 24g + 24g | 11 + 10 GB |

The big cohorts get fewer tasks because each of their steps is slower.

## Per machine

1. Create the VMs from your computer: `bash scripts/htan/create_machines.sh` (5 x n2-highmem-16, 550 GB boot disk,
   `htan-datasets` attached read-only). Detach the disk from the old VM's read-write attachment first.
   The boot disk holds the run folders (~20 GB per run; ~13 GB with `PRUNE_CHECKPOINTS=1`).
2. `git clone https://github.com/vanallenlab/agentic-ai-codebase && cd agentic-ai-codebase`
3. Put the `export ANTHROPIC_API_KEY=...` (and `NCBI_API_KEY`, `WANDB_API_KEY`) lines in `~/.bashrc`;
   `docker login ghcr.io` (the image is private: a GitHub token with `read:packages`).
4. `bash scripts/htan/setup_machine.sh /dev/disk/by-id/google-htan-datasets`
   (installs docker/tmux/uv if missing, mounts the data disk ro at `~/htan-disk-mt`, pulls the image).
5. `DRY_RUN=1 bash scripts/htan/machine_<N>.sh`, then `bash scripts/htan/machine_<N>.sh`.
6. Watch: `tmux ls`, `tmux attach -t htan_<cohort>`; finished tasks: `ls output/*/*/*/DONE`.

## Results to a bucket (so the machine disks never fill up)

A full-size run is ~13-30 GB, so seven models do not fit on a 550 GB disk. With `UPLOAD_TO` set,
each run folder (without its `checkpoints/`) is uploaded to Cloud Storage as soon as its task ends (done, failed or stopped) and
deleted locally once the upload is verified (same files and bytes in the bucket). If an upload fails,
the local copy is kept and the runs go on. Pointer files and DONE markers stay on the machine, so
finished tasks are still skipped.

1. The bucket is `gs://m3a-runs-storage` (project vanallen-sjohri, us-central1, the VMs' region, so uploads
   are free and fast; private, uniform access).
2. On each machine: `echo 'export UPLOAD_TO=gs://m3a-runs-storage/htan' >> ~/.bashrc`.
3. Upload the runs already on the machine (the Opus 5.5 ones) and free their space:
   `DRY_RUN=1 bash scripts/htan/upload_runs.sh` to list them, then `bash scripts/htan/upload_runs.sh`.
4. `DRY_RUN=1 bash scripts/htan/machine_<N>.sh` now also checks that the bucket is writable.

Layout in the bucket: `agent-runs/<run id>/` (the run folders) and `output/<model>/<cohort>/<task>/`
(pointer files naming each run id). Get everything back with
`gcloud storage rsync -r gs://m3a-runs-storage/htan/agent-runs ~/agent-runs` (and `.../output output`).

Options (environment variables before the command):
- `MODELS="gpt-6-1-terra glm-5-3-flash"` runs only those sets, in that order (default: all of them;
  make more with `scripts/make_model_configs.py`).
- `PRUNE_CHECKPOINTS=0` keeps each run's `checkpoints/` (~7 GB) and uploads it; by default the machine scripts
  and `upload_runs.sh` delete it when the run ends (retries start a new run, nothing reads them later).
- `MIN_FREE_GB=60` (default): a session stops before a task when the runs disk has less free space;
  free space (or grow the disk) and run the machine script again.
- A model whose key / model check fails is skipped and the next model runs; the pre-flight needs
  `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `OPENROUTER_API_KEY` in `~/.bashrc`.

Without `UPLOAD_TO`, results stay on each machine (`output/<model>/<cohort>/` pointer files and the run folders in `~/agent-runs`);
copy both back, e.g. `rsync -a vm:agentic-ai-codebase/output/ output/` and
`rsync -a vm:agent-runs/ ~/agent-runs/` (run folder ids are random, so they do not collide).
