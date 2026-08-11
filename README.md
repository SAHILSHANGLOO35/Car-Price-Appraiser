# Used Car Price Appraiser 🚗💰

An ML project on **handling high-cardinality categorical features** (hundreds of Makes, Models, Trims) with **target encoding** for a vehicle-price regression model — delivered as:

1. **The reference Python solution** (Pandas · Category Encoders `TargetEncoder` · Scikit-Learn), presented as a copyable, documented script on the page.
2. **A live in-browser demo** that faithfully re-implements the same pipeline in JavaScript, so the target encoding, regression, and MAE/R² evaluation actually run and can be explored interactively.

## Project Goals
- Build a regression model estimating used-vehicle prices from specifications and condition.
- Evaluate with **Mean Absolute Error (MAE)** and **R-Squared (R²)**.
- **The Stretch:** tame ~544 unique (Make, Model, Trim) combinations without a one-hot blow-up, using smoothed target (mean) encoding.

## Currently Completed Features
- ✅ Seeded synthetic dataset generator: 4,000 listings, 20 makes, 109 make·model pairs, 544 make·model·trim combos, realistic depreciation / mileage / condition / accident pricing structure.
- ✅ **Smoothed TargetEncoder** (same formula family as `category_encoders.TargetEncoder`): `enc = (n·mean_cat + m·mean_global)/(n+m)`, composite interaction keys (`make+model`, `model+trim`), global-mean fallback for unseen categories.
- ✅ **Ridge regression** (closed-form normal equations with standardization) on a **log-price target**.
- ✅ Seeded 80/20 train/test split; evaluation vs. a mean-prediction baseline.
- ✅ Live metrics: **Test MAE ≈ $2,092 · Test R² ≈ 0.911** (baseline MAE ≈ $9k+); train metrics shown as an overfit check.
- ✅ Interactive appraiser form (make/model/trim cascading dropdowns, year & mileage sliders, condition, fuel, transmission, owners, accident flag) with instant price + ±MAE range and a per-feature encoding breakdown.
- ✅ Four charts (Chart.js): predicted-vs-actual scatter, error histogram, learned encoding per make, standardized coefficients.
- ✅ Full annotated Python solution (Ridge + HistGradientBoosting pipelines, leak-free CV, single-car appraisal) with copy button.

## Functional Entry URIs
| Path | Description |
|---|---|
| `index.html` | Single-page app: hero stats → `#appraiser-section` → `#metrics-section` → `#encoding-section` → `#python-section` |

No backend/API endpoints — everything (data generation, training, inference) runs client-side.

## Data Models & Storage
- No persistent storage; the dataset is regenerated deterministically (seed 42) on each page load.
- Row shape: `{make, model, trim, year, mileage, condition, fuel, transmission, accident, owners, price}`.

## Key Files
```
index.html      — page structure, Python solution walkthrough
css/style.css   — form/metric/encoding-bar styles
js/data.js      — seeded synthetic dataset generator (ground-truth pricing fn)
js/model.js     — TargetEncoder, RidgeRegression, split, MAE/R²/RMSE, pipeline
js/main.js      — UI glue: training, charts, appraiser form
```

## Key Lessons (The Stretch)
- One-hot on 900+ trims ⇒ sparse blow-up + overfitting rare levels; target encoding gives **one dense, informative column** per feature.
- `smoothing` / `min_samples_leaf` shrink rare categories toward the global mean — the bias/variance dial for high cardinality.
- **Fit the encoder inside the CV pipeline** — fitting on full data leaks the target and inflates R².
- Unseen categories at inference fall back to the global mean.
- Log-target regression handles the multiplicative structure of car prices.

## Features Not Yet Implemented
- Uploading a real CSV (e.g. Kaggle Craigslist/CarDekho) into the browser demo.
- K-fold / leave-one-out target encoding in the JS demo (Python version covers CV).
- Tree-based model (gradient boosting) in-browser; adjustable smoothing/alpha sliders.

## Recommended Next Steps
1. Add a CSV upload (PapaParse) to train on real listings client-side.
2. Add UI sliders for encoder `smoothing` and Ridge `alpha` to visualize the bias/variance trade-off live.
3. Implement out-of-fold target encoding in JS to demonstrate leakage prevention interactively.
4. Compare encoders side-by-side (one-hot vs. ordinal vs. target) with a metrics table.

## Deployment
To publish this site, use the **Publish tab** — it deploys the project and returns a live URL.
