# Batch screening reproduction code

Code for data preparation, predictor fitting, inspection allocation and statistical evaluation.

## Setup

Use Python 3.12 and run commands from the repository root:

```bash
python -m pip install -r requirements.txt
python reproduce.py --verify-only
```

The recorded environment used CPU computation on Windows. Model fitting uses the fixed seeds in the source. Numerical libraries and hardware can affect borderline predictions after refitting.

## Run

```bash
python reproduce.py --prepare-only
python reproduce.py
```

The preparation command downloads the four public inputs, verifies their SHA-256 digests, and builds the split, fingerprints and development partitions. The full command additionally refits the predictors and runs the evaluation sequence. Full training includes five partitions, three model seeds and nested cross-fitting, and can take substantial CPU time.

Data are downloaded to `data/raw/`; generated arrays, tables and execution records are written to `results/`. The input URLs and expected digests are defined in `download_data.py`. If the providers change a response, the downloader stops on a digest mismatch. Existing matching files can be used offline.

```bash
python reproduce.py --list
python reproduce.py --analysis-only
python download_data.py --label-history
```

`--list` prints the execution order. `--analysis-only` recomputes numerical summaries from previously generated predictions and inspection lists. Run the full sequence first; these intermediate files are created locally.

`--label-history` is a separate provenance check on Harvard Dataverse files 6580521 and 6695858. It pairs the records by their original order and checks the compound IDs and submitted structure strings before counting flipped binary labels. It verifies 2,035 matched records, 2,034 distinct compound IDs and 2,035 label inversions. The historical file is optional for fitting; the four study inputs suffice for the analysis sequence.

## Computational steps

| Task | Script |
|---|---|
| Frozen split, fingerprints and partitions | `code/make_split.py`, `code/make_features.py`, `code/make_partitions.py` |
| Predictor and baseline fitting | `code/train_models.py` |
| Development and held-out evaluation | `code/analyze_predictions.py`, `code/confirm_holdout.py`, `code/replay_policies.py`, `code/analyze_holdout.py` |
| Nested cross-fitting | `code/nested_sensitivity.py`, `code/nested_crossfit.py` |
| Endpoint sensitivity | `code/endpoint_sensitivity.py`, `code/endpoint_seeds.py` |
| Capacity, cost and family analyses | `code/analyze_capacity.py`, `code/compare_designs.py`, `code/analyze_budget_families.py` |
| Source overlap and independent-batch evaluation | `code/check_structure_overlap.py`, `code/external_replay.py` |
| Family-resampled penalty crossover for the fixed one-call lists | `code/cost_crossover.py` |
| Fold-local policies, class-specific losses, calibration, deduplication and ideal upper bound | `code/external_review_analysis.py` |
| Boundary-only rescoring at a fixed quota or common budget | `code/boundary_rescoring.py` |
| Referral-stage calibration and cross-fitted comparisons of staged lists | `code/stage_calibration.py` |

## Locating numerical results

Paths below are relative to the generated `results/` directory.

| Quantity | Generated source |
|---|---|
| Source, split and class counts | `split_manifest.json`, `split_pampa.csv` |
| Scores, direct decisions, expected uniform inspection and fixed-list errors | `replay/policy_runs.csv`, `replay/paired_contrasts.csv` |
| Outer-fold-local quotas, pooled rankings and conditional intervals | `validation/nested_all_runs.csv`, `validation/nested_all_summary.json` |
| Primary fold-local estimates, paired intervals, class-specific risks and duplicate-record sensitivity | `external_review/policy_summary.csv`, `external_review/paired_contrasts.csv`, `external_review/fold_profile.csv` |
| Calibration and boundary-only rescoring | `external_review/brier.csv`, `external_review/boundary_rescoring.csv` |
| Observed and predicted errors by referral stage; error under the two stage-scoring rules | `external_review/stage_historical_calibration.csv`, `external_review/stage_calibration.csv`, `external_review/stage_policy_summary.csv` |
| Two fitted lists at fixed quota and cost crossover | `replay/cost_crossover.json` |
| Counts and paired differences after reopening the 407-record batch | `validation/holdout_policies.csv`, `validation/holdout_contrasts.csv` |
| Matched-quota and common-budget comparisons | `design_comparison/cost_ratio_grid.csv` |
| Recovery of families with at least one passing member | `design_comparison/family_runs.csv`, `design_comparison/family_contrasts.csv` |
| Independent laboratory replay and uncertainty | `external_pampa/manifest.json`, `external_pampa/policies.csv`, `external_pampa/contrasts.csv` |

The following map identifies the computed inputs for each manuscript exhibit. All paths use the names created by the released calculation sequence.

| Exhibit | Generated inputs under `results/` |
|---|---|
| Table 1 (evidence design) | `split_manifest.json`, `validation/nested_all_summary.json`, `validation/holdout_manifest.json`, `external_pampa/manifest.json`; the analysis chronology also uses the study protocols |
| Table 2 | `external_review/policy_summary.csv`, `external_review/paired_contrasts.csv`, `external_review/queue_overlap.csv` |
| Figure 2 | `validation/nested_all_summary.json` (fold-local results), `validation/nested_all_runs.csv`, `validation/nested_all_item_scores.csv.gz` (per-run list overlap) |
| Table 3; Figure 3 | `replay/policy_runs.csv`, `replay/paired_contrasts.csv` |
| Table 4; Figure 6A–B | `validation/holdout_policies.csv`, `validation/holdout_contrasts.csv` |
| Table 5; Figure 6C,E | `external_pampa/policies.csv`, `external_pampa/contrasts.csv` |
| Table A1 | `external_review/stage_calibration.csv`, `external_review/stage_policy_summary.csv` |
| Table A2 | `external_review/fold_profile.csv` |
| Table A3 | `replay/observer_ablation.csv` |
| Figure 1 | `replay/accounting.json`, `validation/nested_all_summary.json`, `external_pampa/policies.csv` |
| Figure 4 | `replay/policy_runs.csv`, `replay/observer_ablation.csv`, `replay/cost_crossover.json` |
| Figure 5 | `design_comparison/cost_ratio_grid.csv`, `design_comparison/family_runs.csv` |
| Figure 6D | `sensitivity/endpoint_seeds/paired_contrasts.csv` |
| Figure A1 | `replay/repetition.csv`, `replay/illustrative_run.csv`, `replay/calibration_bins.csv`, `replay/paired_contrasts.csv` |
| Figure A2 | `replay/policy_runs.csv`, `replay/historical_reproduction.csv`, `replay/accounting.json`, `replay/forest_check.csv` |
| Figure A3 | `replay/policy_runs.csv`, `replay/paired_contrasts.csv`, `replay/accounting.json`, `validation/holdout_policies.csv`, `validation/holdout_contrasts.csv` |

To reproduce from scratch, start from a fresh copy of this source package and the pinned dependencies. Run `python reproduce.py` with an empty `results/` directory (or none). The downloader also accepts exact copies of the public input files in `data/raw/`. For offline use, retain their original bytes, including line endings. The source manifest checks both named configuration files, all analysis scripts and the instructions.

Each computational step can also be invoked directly with `python code/<script>.py` after its inputs have been generated. To force fresh nested inner fits after a completed run, remove the locally generated `results/validation/nested_all_p*_s*.npz` checkpoints before repeating `code/nested_crossfit.py`.

## Source data and identifiers

The MIT license covers this code. The numerical pipeline obtains public source files directly; no record-level data are distributed in the code archive. Compound IDs identify public records when matching or excluding duplicates. Row indices and scaffold-group identifiers generated during execution index a particular local calculation.

| Input | Provider and access terms recorded for this release |
|---|---|
| NCATS task, release 73.0, file 6695858 | Harvard Dataverse, DOI 10.7910/DVN/21LKWG. Dataset version metadata identifies CC0-1.0 and lists the file as unrestricted. |
| NCATS companion, release 73.0, file 6695857 | Same dataset version, CC0-1.0, unrestricted file. The optional comparison file 6580521 in release 72.0 is also listed under CC0-1.0. |
| NCATS measurements, PubChem BioAssay 1508612 | Public NCATS submission. Download from PubChem using the URL in `download_data.py` and preserve the depositor attribution. No separate depositor permission to redistribute the table is claimed here. |
| External measurements, PubChem BioAssay 624339 | Public Sanford-Burnham submission. Download from PubChem using the URL in `download_data.py` and preserve the depositor attribution. No separate depositor permission to redistribute the table is claimed here. |
