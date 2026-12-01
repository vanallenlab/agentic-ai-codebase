# Re-runs of crashed tasks

Copies of the original configs (byte-identical, same `output_base_dir`), so a re-run writes its pointer
and DONE marker in the original task's output folder and the newest run there is the one scored.
They run first in the cohort's `new_<cohort>` session (`scripts/htan/new_models/machine_<N>.sh`;
`RERUNS=0` skips them); a task that already has a DONE marker is skipped.

| Cohort | Model | Task | Original run | Why re-run |
|---|---|---|---|---|
| hnsc | kimi-k3-1-pro | pancancer_pathology_lymphovascular_invasion | 5081f1083bce (2026-11-28) | harness_error: JSONDecodeError (broken OpenRouter response) |
| paad | kimi-k3-1-pro | cancertype_annotation | 9fb63dbdfdb6 (2026-11-28) | harness_error: JSONDecodeError (broken OpenRouter response) |
| cesc | glm-5-3-flash | pathology_stromal_invasion | d3dd8c1c2dc3 (2026-11-27) | harness_error: JSONDecodeError (broken OpenRouter response) |
| hgsoc | muse-glimmer-30b | molecular_hrd | 1ebb532de5d8 (2026-11-27) | api_error: 400 |

Added 2026-12-01. Not listed here: the RNA-only (rna_vision) runs that crashed the same way
(muse-glimmer-30b ucec pathology_myometrial_invasion, kimi-k3-1-pro cesc molecular_pik3ca and gbm
celltype_annotation); the ablation sessions retry them by themselves, since they have no DONE marker.
