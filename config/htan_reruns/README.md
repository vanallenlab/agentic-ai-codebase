# Re-runs of crashed tasks, and of tasks hit by the slow marker-peak and inferCNV tools

Copies of the original configs (same `output_base_dir`), so a re-run writes its pointer
and DONE marker in the original task's output folder and the newest run there is the one scored.
They run first in the cohort's `new_<cohort>` session (`scripts/htan/new_models/machine_<N>.sh`;
`RERUNS=0` skips them); a task that already has a DONE marker is skipped, except for configs with a `rerun_tag` (below).

## Crashed tasks

| Cohort | Model | Task | Original run | Why re-run |
|---|---|---|---|---|
| hnsc | kimi-k3-1-pro | pancancer_pathology_lymphovascular_invasion | 5081f1083bce (2026-11-28) | harness_error: JSONDecodeError (broken OpenRouter response) |
| paad | kimi-k3-1-pro | cancertype_annotation | 9fb63dbdfdb6 (2026-11-28) | harness_error: JSONDecodeError (broken OpenRouter response) |
| cesc | glm-5-3-flash | pathology_stromal_invasion | d3dd8c1c2dc3 (2026-11-27) | harness_error: JSONDecodeError (broken OpenRouter response) |
| hgsoc | muse-glimmer-30b | molecular_hrd | 1ebb532de5d8 (2026-11-27) | api_error: 400 |

Added 2026-12-01. Not listed here: the RNA-only (rna_vision) runs that crashed the same way
(muse-glimmer-30b ucec pathology_myometrial_invasion, kimi-k3-1-pro cesc molecular_pik3ca and gbm
celltype_annotation); the ablation sessions retry them by themselves, since they have no DONE marker.

## Tasks hit by the slow `scATAC_identify_marker_peaks` (`rerun_tag: marker_peaks_fix`)

Before commit 179680a the tool ran SnapATAC2's per-peak `diff_test`, which ran into the 2 h per-call limit
(or failed on an empty result, or ran out of memory). These are the newest runs in the bucket, as of
2026-12-02, of the 7 models' main benchmark and ATAC-only arm (`atac_vision`) that had at least one such
failed call. Runs whose calls all succeeded, or only failed on the model's own bad arguments, are not
re-run. Each config is the original config (main: `config/htan/<model>/`, ATAC-only:
`config/htan_ablation/<model>/atac_vision/`, file `<model>__atac_vision__<task>.yaml`) plus
`rerun_tag: marker_peaks_fix`: the runner then marks it done with `DONE_rerun_marker_peaks_fix` instead of
`DONE`, so it runs although the original task is done. It writes to the original output folder, so the
re-run is the newest run there. GLM cesc pathology_stromal_invasion (main) is also affected, but it is
already re-run above. Why: timeout = the call hit the 2 h limit; empty_result_bug = KeyError on an empty
result; oom = the worker ran out of memory.

| Cohort | Model | Arm | Task | Original run | Why |
|---|---|---|---|---|---|
| brca | glm-5-3-flash | atac_vision | cancertype_annotation | a23754e64dca (2026-12-02) | timeout |
| brca | glm-5-3-flash | main | cancertype_annotation | 0a9b9a53caa9 (2026-11-27) | timeout |
| brca | glm-5-3-flash | main | pancancer_pathology_lymphovascular_invasion | 730223f44942 (2026-11-27) | timeout |
| brca | muse-spark-open | atac_vision | cancertype_annotation | 797ed13b5ab7 (2026-12-02) | timeout |
| brca | muse-spark-open | atac_vision | molecular_er_luminal | 513e88f69909 (2026-12-02) | timeout |
| brca | opus-5-5 | atac_vision | molecular_pik3ca | 3426c2ef2c50 (2026-12-01) | timeout |
| brca | opus-5-5 | atac_vision | molecular_pr_negative | fb63c53afe98 (2026-12-01) | timeout |
| brca | opus-5-5 | atac_vision | pancancer_pathology_lymphovascular_invasion | 2262a16518e4 (2026-12-01) | timeout |
| brca | opus-5-5 | main | pathology_mitotic | d3001acddfb9 (2026-11-26) | timeout |
| cesc | glm-5-3-flash | atac_vision | cancersite_annotation | 677b4b8cd07f (2026-12-02) | timeout |
| cesc | glm-5-3-flash | main | cancertype_annotation | 9cbb0e261640 (2026-11-27) | timeout |
| cesc | glm-5-3-flash | main | pancancer_pathology_lymphovascular_invasion | c684f39c2a31 (2026-11-27) | timeout |
| cesc | kimi-k3-1-pro | main | pancancer_clinical_survival | 2df70af7eeac (2026-11-28) | timeout |
| cesc | muse-glimmer-30b | main | cancertype_annotation | 6c6e46dd7f08 (2026-11-28) | timeout |
| cesc | muse-spark-open | atac_vision | cancersite_annotation | 3cb3bafafcf3 (2026-12-02) | timeout |
| cesc | muse-spark-open | atac_vision | cancertype_annotation | eeb93e0e96f8 (2026-12-02) | timeout |
| cesc | muse-spark-open | atac_vision | molecular_pik3ca | 90960ce81596 (2026-12-02) | timeout |
| cesc | muse-spark-open | atac_vision | pancancer_pathology_histologic_grade | ae8f1c295557 (2026-12-02) | timeout |
| cesc | muse-spark-open | main | molecular_pik3ca | 27bdb7153207 (2026-11-27) | timeout |
| cesc | muse-spark-open | main | pancancer_pathology_lymphovascular_invasion | e715abd8e58a (2026-11-27) | timeout |
| cesc | muse-spark-open | main | pathology_stromal_invasion | d88f9bc5b607 (2026-11-28) | timeout |
| cesc | opus-5-5 | atac_vision | molecular_pik3ca | bba0b56d2ba8 (2026-12-01) | timeout |
| cesc | opus-5-5 | atac_vision | pancancer_clinical_survival | 672cc515ea47 (2026-12-01) | timeout |
| cesc | opus-5-5 | atac_vision | pancancer_pathology_lymphovascular_invasion | 7db9c20c236d (2026-12-01) | timeout |
| cesc | opus-5-5 | atac_vision | pathology_histotype | b4fa180f5a8e (2026-12-01) | timeout |
| cesc | opus-5-5 | atac_vision | pathology_stromal_invasion | 1b3bded2c1bd (2026-12-02) | timeout |
| coadread | glm-5-3-flash | atac_vision | cancersite_annotation | c5e63e8241c0 (2026-12-02) | timeout |
| coadread | glm-5-3-flash | main | celltype_annotation | 5fbf54542365 (2026-11-27) | timeout |
| coadread | muse-spark-open | atac_vision | cancersite_annotation | 438369146820 (2026-12-02) | timeout |
| coadread | muse-spark-open | atac_vision | cancertype_annotation | f0fa559ce1ac (2026-12-02) | timeout |
| coadread | muse-spark-open | atac_vision | clinical_neoadjuvant_crt | 01c4f47ef86b (2026-12-02) | timeout |
| coadread | opus-5-5 | atac_vision | clinical_neoadjuvant_crt | 55426fd6ae50 (2026-12-01) | timeout |
| coadread | opus-5-5 | atac_vision | pancancer_pathology_lymphovascular_invasion | 9b7667774028 (2026-12-01) | timeout |
| coadread | opus-5-5 | atac_vision | pathology_tumor_deposits | 4823775206e2 (2026-12-01) | timeout |
| gbm | glm-5-3-flash | atac_vision | cancersite_annotation | 904218c0e0e2 (2026-12-01) | timeout |
| gbm | glm-5-3-flash | atac_vision | cancertype_annotation | 5dce1d928cd7 (2026-12-01) | timeout |
| gbm | glm-5-3-flash | atac_vision | celltype_annotation | 6e4ace2b29aa (2026-12-01) | timeout |
| gbm | kimi-k3-1-pro | atac_vision | cancersite_annotation | 0822969e77e1 (2026-12-02) | timeout |
| gbm | kimi-k3-1-pro | main | celltype_annotation | 487128814e09 (2026-11-27) | timeout |
| gbm | muse-glimmer-30b | atac_vision | cancertype_annotation | 636a7f90009f (2026-12-02) | timeout |
| gbm | muse-glimmer-30b | main | cancertype_annotation | bec4ef6974a6 (2026-11-27) | empty_result_bug |
| gbm | muse-glimmer-30b | main | celltype_annotation | 132da8dfd811 (2026-11-27) | timeout |
| gbm | muse-spark-open | atac_vision | cancersite_annotation | a0e214ecff93 (2026-12-02) | timeout |
| gbm | muse-spark-open | atac_vision | cancertype_annotation | c3abfdeea063 (2026-12-02) | timeout |
| hgsoc | glm-5-3-flash | atac_vision | cancersite_annotation | 807bc93ad6f6 (2026-12-01) | timeout |
| hgsoc | glm-5-3-flash | atac_vision | cancertype_annotation | 66dac462c5d6 (2026-12-01) | timeout |
| hgsoc | glm-5-3-flash | atac_vision | celltype_annotation | eb1cfc196ca3 (2026-12-02) | timeout |
| hgsoc | glm-5-3-flash | atac_vision | clinical_platinum_response | 98e62d63ac8c (2026-12-02) | timeout |
| hgsoc | glm-5-3-flash | main | clinical_platinum_response | 9fe49b3ba745 (2026-11-27) | timeout |
| hgsoc | kimi-k3-1-pro | main | clinical_platinum_response | 1ee7bfa9d20a (2026-11-27) | timeout |
| hgsoc | muse-glimmer-30b | main | cancersite_annotation | 9b2cc52b813b (2026-11-27) | timeout |
| hgsoc | muse-glimmer-30b | main | cancertype_annotation | b577a2110126 (2026-11-27) | timeout |
| hgsoc | muse-spark-open | atac_vision | cancersite_annotation | 365b485c08d5 (2026-12-02) | timeout |
| hgsoc | muse-spark-open | atac_vision | cancertype_annotation | 7f233fc486c5 (2026-12-02) | timeout |
| hgsoc | muse-spark-open | atac_vision | molecular_ccne1_amplification | 07525c507abd (2026-12-02) | timeout |
| hgsoc | opus-5-5 | atac_vision | pancancer_molecular_chromosomal_instability | 49516dfd5d79 (2026-12-01) | timeout |
| hnsc | glm-5-3-flash | atac_vision | cancertype_annotation | 4c67ad23bfed (2026-12-01) | timeout |
| hnsc | glm-5-3-flash | atac_vision | celltype_annotation | 2d10dfd408d5 (2026-12-02) | timeout |
| hnsc | glm-5-3-flash | main | pancancer_pathology_histologic_grade | 7f91f294bbfa (2026-11-27) | timeout |
| hnsc | glm-5-3-flash | main | pancancer_pathology_lymphovascular_invasion | 3436998f0fe8 (2026-11-27) | timeout |
| hnsc | glm-5-3-flash | main | pathology_depth_of_invasion | 03ac024bef6d (2026-11-27) | oom |
| hnsc | kimi-k3-1-pro | main | pathology_extracapsular_extension | 26337191b49f (2026-11-28) | timeout |
| hnsc | muse-glimmer-30b | main | cancersite_annotation | 03ba9dfcc037 (2026-11-28) | timeout |
| hnsc | muse-glimmer-30b | main | pathology_depth_of_invasion | 3e0787137b0a (2026-11-28) | empty_result_bug |
| hnsc | muse-spark-open | atac_vision | cancersite_annotation | 26f14e45b2d3 (2026-12-02) | timeout |
| hnsc | muse-spark-open | atac_vision | cancertype_annotation | f640f85aa2b4 (2026-12-02) | timeout |
| hnsc | muse-spark-open | atac_vision | molecular_hpv_positive | 90d9f1c7a4c6 (2026-12-02) | timeout |
| hnsc | muse-spark-open | atac_vision | pancancer_clinical_survival | 89e0a00c9c47 (2026-12-02) | timeout |
| hnsc | muse-spark-open | main | pancancer_clinical_survival | e64ae8e46875 (2026-11-27) | timeout |
| hnsc | muse-spark-open | main | pancancer_pathology_histologic_grade | a483d4295b20 (2026-11-28) | timeout |
| hnsc | opus-5-5 | atac_vision | pathology_bone_invasion | 256b83c1eaad (2026-12-01) | timeout |
| hnsc | opus-5-5 | atac_vision | pathology_extracapsular_extension | a625fd64f7bf (2026-12-01) | timeout |
| mm | glm-5-3-flash | atac_vision | cancersite_annotation | f3fb9fb86dc8 (2026-12-01) | timeout |
| mm | glm-5-3-flash | atac_vision | cancertype_annotation | add03deaa5dd (2026-12-01) | timeout |
| mm | glm-5-3-flash | atac_vision | celltype_annotation | 41a45c980ed2 (2026-12-01) | timeout |
| mm | glm-5-3-flash | main | cancertype_annotation | b16f213bf42d (2026-11-26) | timeout |
| mm | kimi-k3-1-pro | atac_vision | cancertype_annotation | 57410fe2e9a2 (2026-12-02) | timeout |
| mm | muse-glimmer-30b | atac_vision | cancersite_annotation | ae95f3dbbb84 (2026-12-02) | timeout |
| mm | muse-glimmer-30b | atac_vision | cancertype_annotation | e420f280fdb7 (2026-12-02) | timeout |
| mm | muse-glimmer-30b | atac_vision | celltype_annotation | 459f33eeb468 (2026-12-02) | empty_result_bug |
| mm | muse-glimmer-30b | main | cancertype_annotation | b6bce774a6d9 (2026-11-26) | empty_result_bug |
| mm | muse-glimmer-30b | main | celltype_annotation | b384093b002b (2026-11-27) | timeout |
| mm | muse-spark-open | atac_vision | cancersite_annotation | eec7a688268b (2026-12-02) | timeout |
| mm | muse-spark-open | atac_vision | cancertype_annotation | 5741123f9cae (2026-12-02) | timeout |
| paad | glm-5-3-flash | atac_vision | cancersite_annotation | 20306d470b00 (2026-12-01) | timeout |
| paad | glm-5-3-flash | atac_vision | cancertype_annotation | 0ac78a216936 (2026-12-01) | timeout |
| paad | glm-5-3-flash | atac_vision | celltype_annotation | 1579b00556f0 (2026-12-02) | timeout |
| paad | glm-5-3-flash | atac_vision | clinical_survival | e1cabc70b7e0 (2026-12-02) | timeout |
| paad | glm-5-3-flash | main | cancertype_annotation | b34f82d22399 (2026-11-26) | timeout |
| paad | glm-5-3-flash | main | pancancer_clinical_survival | cebdd306484e (2026-11-27) | timeout |
| paad | glm-5-3-flash | main | pancancer_pathology_lymphovascular_invasion | 0576dce9dd7a (2026-11-27) | timeout |
| paad | muse-glimmer-30b | main | pancancer_pathology_lymphovascular_invasion | 9e9834e347a6 (2026-11-28) | timeout |
| paad | muse-spark-open | atac_vision | cancertype_annotation | 4571ad650a66 (2026-12-02) | timeout |
| paad | muse-spark-open | atac_vision | pancancer_pathology_histologic_grade | 9df5e456196b (2026-12-02) | timeout |
| paad | opus-5-5 | atac_vision | clinical_survival | 92ce20d5fd72 (2026-12-01) | timeout |
| skcm | glm-5-3-flash | atac_vision | cancersite_annotation | 8aad189acf24 (2026-12-02) | timeout |
| skcm | glm-5-3-flash | main | clinical_survival | 55c2f618f1f9 (2026-11-26) | timeout |
| skcm | glm-5-3-flash | main | molecular_nras_mutant | 339bd0e2da16 (2026-11-27) | timeout |
| skcm | glm-5-3-flash | main | pancancer_clinical_survival | 6e870ae306ec (2026-11-27) | timeout |
| skcm | muse-glimmer-30b | main | cancersite_annotation | d1152e1ce73e (2026-11-27) | timeout |
| skcm | muse-glimmer-30b | main | cancertype_annotation | d259415fb16c (2026-11-27) | timeout |
| skcm | muse-glimmer-30b | main | pancancer_clinical_survival | ec654825e801 (2026-11-27) | timeout |
| skcm | muse-spark-open | atac_vision | cancersite_annotation | 2e6149c03344 (2026-12-02) | timeout |
| skcm | muse-spark-open | atac_vision | molecular_braf_v600e | c64844135353 (2026-12-02) | timeout |
| skcm | muse-spark-open | atac_vision | molecular_nras_mutant | 9b99a2dc4ef4 (2026-12-02) | timeout |
| skcm | opus-5-5 | atac_vision | clinical_survival | 917e641dddbd (2026-12-01) | timeout |
| skcm | opus-5-5 | atac_vision | pancancer_clinical_survival | 42f0b67685f6 (2026-12-01) | timeout |
| ucec | glm-5-3-flash | atac_vision | cancersite_annotation | d1f26040246f (2026-12-01) | timeout |
| ucec | glm-5-3-flash | atac_vision | cancertype_annotation | c4e9e1cf1ce0 (2026-12-01) | timeout |
| ucec | glm-5-3-flash | atac_vision | celltype_annotation | f937a594ad21 (2026-12-02) | timeout |
| ucec | glm-5-3-flash | atac_vision | molecular_ctnnb1_wnt | 8158b1d91c1c (2026-12-02) | timeout |
| ucec | glm-5-3-flash | atac_vision | molecular_fgfr2 | db52a153837b (2026-12-02) | timeout |
| ucec | glm-5-3-flash | atac_vision | pancancer_molecular_chromosomal_instability | 37f9efa813f1 (2026-12-02) | timeout |
| ucec | glm-5-3-flash | atac_vision | pancancer_pathology_histologic_grade | 8023a96870ec (2026-12-02) | timeout |
| ucec | glm-5-3-flash | main | pancancer_pathology_lymphovascular_invasion | c9c3336ca59b (2026-11-27) | timeout |
| ucec | kimi-k3-1-pro | main | molecular_pole_ultramutator | 2204fbd3cf79 (2026-11-28) | timeout |
| ucec | muse-glimmer-30b | main | cancersite_annotation | 6d1c705754a3 (2026-11-27) | timeout |
| ucec | muse-glimmer-30b | main | cancertype_annotation | 7f3b596a75cf (2026-11-27) | timeout |
| ucec | opus-5-5 | atac_vision | molecular_fgfr2 | 4ab4d806d0b4 (2026-12-01) | timeout |

## Tasks hit by the hanging `scRNA_infercnv` (`rerun_tag: infercnv_fix`)

Before the fix, infercnvpy started one process per host CPU (16 on the run machines, whatever the
container's CPU limit), each densifying 5,000 cells x all genes; past the worker's memory limit a process
was killed and the call failed (BrokenProcessPool, out of memory) or hung until the 2 h limit. These are
the newest runs in the bucket, as of 2026-12-02, of the 7 models' main benchmark and RNA-only arm
(`rna_vision`, file `<model>__rna_vision__<task>.yaml`) in which the tool call ran for the full 2 h
(timed out, or was killed at the limit); runs where it failed within minutes (the model got an error and
went on), or failed on the model's own arguments, are not re-run. 7 more affected main tasks are already in
the marker-peak list above, and their re-run gets both fixes. Why: timeout = the 2 h limit;
crashed = killed (out of memory) at the 2 h mark.

| Cohort | Model | Arm | Task | Original run | Why |
|---|---|---|---|---|---|
| brca | glm-5-3-flash | main | pancancer_molecular_chromosomal_instability | 3c2294204582 (2026-11-27) | timeout |
| brca | glm-5-3-flash | rna_vision | pancancer_molecular_chromosomal_instability | e2a6f68c95f0 (2026-12-01) | timeout |
| cesc | glm-5-3-flash | main | cancersite_annotation | 9e8ec550e2a0 (2026-11-26) | timeout |
| cesc | glm-5-3-flash | main | celltype_annotation | ef586dde8a62 (2026-11-27) | crashed |
| cesc | glm-5-3-flash | rna_vision | pancancer_molecular_chromosomal_instability | e582920a3690 (2026-12-01) | timeout |
| cesc | opus-5-5 | main | pancancer_molecular_chromosomal_instability | b9f6ece0067c (2026-11-25) | timeout |
| coadread | glm-5-3-flash | main | pancancer_molecular_chromosomal_instability | 8e7a5aa3245a (2026-11-27) | timeout |
| coadread | opus-5-5 | main | celltype_annotation | 3f8ac28b7305 (2026-11-25) | crashed |
| hgsoc | glm-5-3-flash | main | cancertype_annotation | fb4d2e3a93cf (2026-11-26) | crashed |
| hgsoc | glm-5-3-flash | main | celltype_annotation | d715e535ee91 (2026-11-26) | crashed |
| hgsoc | glm-5-3-flash | rna_vision | pancancer_molecular_chromosomal_instability | f8b266779a16 (2026-11-30) | timeout |
| hgsoc | muse-glimmer-30b | rna_vision | molecular_myc_amplification | 703417fb320f (2026-12-01) | timeout |
| hnsc | glm-5-3-flash | main | cancertype_annotation | 399ea1acb722 (2026-11-27) | crashed |
| hnsc | glm-5-3-flash | main | pancancer_molecular_chromosomal_instability | 5f664a6321d5 (2026-11-27) | timeout, crashed |
| hnsc | glm-5-3-flash | rna_vision | cancertype_annotation | 83cedbd30ce4 (2026-11-30) | crashed |
| hnsc | glm-5-3-flash | rna_vision | pancancer_molecular_chromosomal_instability | cd2a0339e910 (2026-12-01) | timeout |
| hnsc | muse-glimmer-30b | main | molecular_cdkn2a_deletion | f00e397fe4fe (2026-11-28) | crashed |
| hnsc | muse-glimmer-30b | rna_vision | molecular_cdkn2a_deletion | cf5d32fcb222 (2026-12-01) | timeout |
| hnsc | muse-glimmer-30b | rna_vision | pancancer_molecular_chromosomal_instability | 470df41413e1 (2026-12-01) | timeout |
| hnsc | muse-spark-open | main | pancancer_molecular_chromosomal_instability | 04762ffb1598 (2026-11-27) | crashed |
| hnsc | opus-5-5 | main | pancancer_molecular_chromosomal_instability | 1095b50d4cb1 (2026-11-25) | crashed |
| paad | glm-5-3-flash | main | pancancer_molecular_chromosomal_instability | 2487bda565b2 (2026-11-27) | timeout |
| paad | muse-glimmer-30b | main | molecular_cdkn2a_deletion | a6fab0f4f7bb (2026-11-27) | timeout |
| paad | muse-glimmer-30b | rna_vision | molecular_cdkn2a_deletion | c27430af0d3c (2026-12-01) | timeout |
| paad | opus-5-5 | main | pancancer_molecular_chromosomal_instability | 8906eb0a9e18 (2026-11-25) | timeout |
| skcm | glm-5-3-flash | main | pancancer_molecular_chromosomal_instability | 79be6524f05f (2026-11-27) | crashed |
| skcm | muse-glimmer-30b | main | molecular_cdkn2a_deletion | 4c52cc7a78cc (2026-11-27) | crashed |
| skcm | muse-glimmer-30b | rna_vision | molecular_cdkn2a_deletion | 070d4945f36e (2026-12-01) | timeout |
| ucec | glm-5-3-flash | main | molecular_pole_ultramutator | 03c57ff444af (2026-11-27) | timeout, crashed |
| ucec | glm-5-3-flash | rna_vision | pathology_serous_vs_endometrioid | 7f57387d52c1 (2026-12-01) | timeout |
| ucec | muse-glimmer-30b | main | pancancer_molecular_chromosomal_instability | 0f2a73a69412 (2026-11-28) | timeout |
| ucec | opus-5-5 | main | pancancer_molecular_chromosomal_instability | a18c2b996e17 (2026-11-25) | timeout |
