# AMML Pricing Competition 2026 — homework

**Team / Kaggle:** PrimalAspid (`primalaspid`)  
**Selected Kaggle submission:** softQ dual `α=0.28/0.72` + activity mid-shift + recency (half-life 15)  
**Public LB (selected):** **0.271813**

Competition: [amml-pricing-competition-2026](https://www.kaggle.com/competitions/amml-pricing-competition-2026)

## Reproduce

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
```

Place `train.csv` and `test.csv` into `data/`, then run:

```bash
python solution.py
```

Output: `results/submission.csv` — same recipe as the selected Kaggle submit.

## Final recipe

1. Calendar features + hierarchical price priors (`prod_`, `c3_`, `l14_`, …) from **train hist only**
2. CatBoost quantile heads: `Quantile:alpha=0.28` (p05) and `Quantile:alpha=0.72` (p95), depth 8, recency weights half-life **15**
3. Bag 2 seeds; enforce `p05 < p95`
4. Activity mid-shift: act0 **−0.002**, act1 **−0.0105**
5. Write `[row_id, price_p05, price_p95]`

## Layout

- `solution.py` — end-to-end pipeline for the selected LB recipe
- `requirements.txt` — dependencies
- `README.md` — this file

No external labeled datasets were used (only competition `train.csv` / `test.csv`).
