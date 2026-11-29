# Diabetic retinopathy grading on APTOS 2019: reproduction + one change (CV, Semester 7)

Reproduces Chaturvedi et al. (arXiv:2004.06334, ordinal DenseNet121) and tests ONE change: focal loss instead of BCE.
**Result: hypothesis not supported.** Severe recall +0.021 (95% interval -0.062 to +0.103), PDR recall -0.027, QWK and AUC unchanged (5 seeds, Tesla T4).

## Layout
- `src/drfocal/`: model, data loading, losses, metrics, training, threshold tuning and analysis.
- `scripts/`: experiment runner and paper builder.
- `notebooks/`: Colab training, results analysis, threshold tuning and ensemble experiments.
- `experiments/`: hypotheses, predictions and run records.
- `results/`: metrics, figures and experiment outputs.
- `paper/`: IEEE-style paper source, generated tables/figures and PDF.
- `milestones/`: literature survey and baseline reproduction.

## Use it
- Read results: open `notebooks/02_results_and_analysis.ipynb`.
- Re-train: upload the project folder to Colab, open `notebooks/01_train_on_colab.ipynb`, select a T4 runtime and run all cells.
- Install dependencies: `pip install -r requirements.txt`.
- Tests: `python tests/test_core.py`.
- CPU smoke run: `python scripts/run_experiments.py --synth --out /tmp/smoke`.
- Paper tables: `python scripts/build_paper.py results/m4_outputs.zip`.

## Notes
The synthetic data path is only for testing code; its metrics are not meaningful research results. Check the author line in `paper/main.tex`. No clinical claim is made.
