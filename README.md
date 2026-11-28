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
```

`--list` prints the execution order. `--analysis-only` recomputes numerical summaries from previously generated predictions and inspection lists. Run the full sequence first; these intermediate files are created locally.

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

Each computational step can also be invoked directly with `python code/<script>.py` after its inputs have been generated. To force fresh nested inner fits after a completed run, remove the locally generated `results/validation/nested_all_p*_s*.npz` checkpoints before repeating `code/nested_crossfit.py`.

The MIT license applies to the code. Downloaded datasets remain subject to their providers' terms.
