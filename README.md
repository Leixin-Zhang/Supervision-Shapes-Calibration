# Supervision Calibration

Experiments for supervision calibration and disagreement/uncertainty prediction across multiple NLP datasets and embedding encoders.

## Project Layout

- `run_all_models*.py`: top-level experiment runners.
- `training/`: shared training code and trainer classes.
- `models/`: model definitions.
- `evaluation/`: metric and evaluator code.
- `data_processing/`: dataset processing and feature loading utilities.
- `data/`: raw and processed dataset files plus dataset-specific loaders.
- `embeddings/`: precomputed embedding tensors.
- `disagreement_prediction/`: current uncertainty/disagreement experiment outputs.
- `disagreement_prediction/result_uncertainty/`: aggregated uncertainty metrics.
- `disagreement_prediction/result_uncertainty_prediction/`: per-example prediction outputs.
- `reports/`: generated tables, figures, and summary CSVs.
- `slurm_logs/`: scheduler logs from cluster runs.

## Common Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Run uncertainty experiments:

```bash
python run_all_models_uncertainty.py --encoder mpnet --dataset hatespeech
```

Use linear probing:

```bash
python run_all_models_uncertainty.py --encoder bert roberta --linear-probing
```

Summarize uncertainty results at temperature 1.0:

```bash
python summarize_uncertainty_temperature1.py
```

Submit an H200 SLURM job:

```bash
sbatch run_uncertainty_h200.slurm
```

## Notes

The runner scripts currently assume they are launched from the project root. Large generated artifacts, caches, checkpoints, embeddings, and SLURM logs are ignored by `.gitignore`; keep only intentionally curated results under version control.

## Data availability

Dataset files, precomputed embeddings, checkpoints, and generated per-example prediction outputs are excluded from this repository. Dataset loader code is included under `data/`; place the required datasets at the paths expected by those loaders before running experiments.
