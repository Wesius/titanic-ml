# Titanic — Kaggle ML Workflow

Kaggle's [Titanic - Machine Learning from Disaster](https://www.kaggle.com/c/titanic) — a class group project where I iterated through ~10 model variants (logistic regression → tuned histogram gradient boosting) and documented every step.

Part of my Advanced Machine Learning class portfolio (Ransom Everglades, 2025–26).

## Approach

The full team workflow lives in `notebooks/titanic_workflow.ipynb`:

1. **EDA** — passenger class, sex, age, family-size relationships with survival (see `reports/EDA_SUMMARY.md`)
2. **Feature engineering** — extract `Title` from `Name`, `FamilySize`, `IsAlone`, ticket groups, deck flags from `Cabin`.
3. **Preprocessing** — median/mode imputation, one-hot encoding, scaling.
4. **Modeling** — compared:
   - Logistic Regression
   - Random Forest
   - Histogram Gradient Boosting
5. **Tuning** — `GridSearchCV` on the strongest model.

## Iterative model variants

Beyond the team notebook, I personally explored a series of **progressively more aggressive feature engineering and stacking strategies** in `src/`, each with its own writeup in `reports/`:

| Variant | Report |
| --- | --- |
| `titanic_advanced.py` | `ADVANCED_MODEL_REPORT.md` |
| `titanic_refined.py` | `REFINED_MODEL_REPORT.md` |
| `titanic_patched.py` | `PATCHED_MODEL_REPORT.md` |
| `titanic_wcg.py`, `titanic_super_wcg.py` | `WCG_MODEL_REPORT.md`, `SUPER_WCG_REPORT.md` |
| `titanic_elite.py` | `ELITE_MODEL_REPORT.md` |
| `titanic_ultimate.py` | `ULTIMATE_MODEL_REPORT.md` |
| `titanic_god_mode.py` | `GOD_MODE_REPORT.md` |
| `titanic_final.py` | `FINAL_MODEL_REPORT.md` + `FINAL_REFLECTION.md` |

The investigations in `src/analyze_males.py` and `src/investigate_edge_cases.py` document specific subgroups (e.g. why male survival is hard) where the models systematically err.

## Deliverables

- `notebooks/titanic_workflow.ipynb` — primary team notebook
- `presentation/titanic_presentation.pdf` — class presentation (LaTeX source included)
- `reports/` — per-variant model reports and final reflection
- `reports/figures/` — generated plots

## How to reproduce

1. Download Titanic data into `data/` (see `data/README.md`).
2. `uv sync`
3. Run `notebooks/titanic_workflow.ipynb` end-to-end, **or** any of the scripts in `src/`.

> Original team project — collaborated with classmates on the notebook portion. The model-variant scripts in `src/` and their reports in `reports/` are my individual deep-dive afterward.
