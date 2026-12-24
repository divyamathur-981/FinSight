# FinSight

Developed by Divya Mathur.

See it live here 🚀 - https://finsight-by-divya.streamlit.app/

Five-module Streamlit academic application: Banking Analytics, ML & Prediction, Stock Portfolio, ARDL & Dynamic Models, and Algorithmic Trading. Includes all agreed P0, P1 and P2 features, with advanced controls kept in expanders. The two original datasets remain independent. Not financial advice.

## Quick start

Python 3.10-3.12 recommended. Extract the entire directory. Copy the two original files into `data/` (see `data/README.md`), or upload them from the sidebar. No database or API key required. Internet access is needed to install dependencies and, optionally, fetch market data.

Windows (PowerShell or Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local address printed by Streamlit (usually http://localhost:8501). Stop the server with Ctrl+C. Keep your original data in the new folder; the ZIP contains code, not proprietary data.

## Features and priorities

| Priority | Implemented feature |
| --- | --- |
| P0-01 / P1-03 | Bank, year and financial indicator filters; historical trends; bank comparison |
| P0-02 | Banking correlation heatmap |
| P0-03 / P0-04 | Three profitability targets and three classification algorithms |
| P0-05 / P0-06 | Six original metrics, balanced accuracy, Youden index, and comparative yearly out-of-sample ROC curves |
| P0-07 | Manual inputs and probabilities/classes from all models |
| P0-08 | Stock returns, historical risk, correlation, drawdown |
| P0-09 | Maximum-Sharpe portfolio, simulations, efficient frontier, allocation |
| P1-01 / P1-02 | Confusion matrix and model interpretation |
| P1-04 | Custom stocks, date range, amount, weights and simulation count |
| P1-05 | Minimum variance, maximum return, equal weight and maximum Sharpe comparison |
| P1-06 | Data-driven descriptive insights and model comparison |
| P2-01 | Excel report downloads for all five modules (PDF not included) |
| P2-02 | Weighted non-preemptive goal programming with soft return and monthly MAD goals, hard allocation cap |
| P2-03 | Custom XLSX/CSV uploads override local files; documented compatible schemas required |
| P2-04 | Optional Yahoo Finance updated historical data, converted to complete monthly returns |
| P2-05 | Adjustable probability cutoff, model comparison criterion and hyperparameters; annual six-bank benchmark |
| P2-06 | Workspace name, selectable chart theme, default dark app and Streamlit native theme settings |

### Frontier fixes
The horizontal legend is above the graph and the Sharpe colour scale is separate on the right. A large gold star, outline and arrow label highlight the actual maximum-Sharpe allocation. The annual risk-free rate is still a visible editable input, default 0%. If all expected excess returns are non-positive, maximum Sharpe need not lie on the mean-variance efficient frontier; the star is not forced onto an incorrect location.

## Methodology

- Bank workbook: headers in one of the first five rows. Decimal ratio units (0.01 = 1%). Filters do not change the ML training sample. Descriptive statistics and correlations use the filtered sample.
- ML: predict next-year ROA/ROE/NIM class from the previous year's ratios. Within each target year, class 1 means strictly above the arithmetic average of the complete six-bank group (including the bank itself); class 0 means equal to or below. Peer means are retrospective ground-truth labels, never input features. Decimal values are compared to the exact six-bank sum to avoid floating-point artifacts at equality. Target years without six observed outcomes are excluded, never filled with made-up outcomes. Training and validation use consecutive bank-year pairs; at least one previous-year predictor must be observed. Expanding-window validation starts after three usable target years; each subsequent target year is evaluated once, with earlier observations only. Medians and scaling are fitted within each training fold. All evaluated rows contribute to confusion-matrix metrics. Sensitivity = TP/(TP+FN), specificity = TN/(TN+FP), precision = TP/(TP+FP), accuracy = (TP+TN)/N, F1 = 2TP/(2TP+FP+FN), balanced accuracy = (sensitivity+specificity)/2, Youden J = sensitivity+specificity−1. AUC is a pair-count-weighted mean of each held-out year's AUC, with half credit for tied scores: compare probabilities from the same fitted fold only. Single-class test years contribute no AUC pairs; ROC curves are by year. Truly undefined ratios are N/A. The majority baseline uses the earlier training majority, with class 0 on an exact tie. The persistence baseline predicts the prior-year peer class when that label is available; show its coverage. Final models are refitted on all historical lagged rows with fixed annual peer labels; future peer means are unknown at forecast time. LR/DT/RF trained separately, seed 42, probability cutoff 0.50. No synthetic records, class resampling, or test-set tuning. Scores and predicted probabilities are exploratory with this small sample; probabilities are not calibrated. Excel exports include annual peer means, fold details, yearly metrics/ROC coordinates and out-of-sample predictions for reproduction.
- Portfolio: first-of-month labels interpreted as monthly decimal returns. Extra non-month-start rows are excluded and disclosed, subject to checking original data semantics. Annual expected arithmetic return = monthly mean x 12; annual covariance = monthly covariance x 12. Long-only, fully invested, no transaction costs. Monte Carlo uses a fixed seed; SLSQP finds best feasible maximum-Sharpe candidate and efficient frontier. Zero-variance individual series are rejected. Custom portfolio historical cumulative returns assume monthly rebalancing. Historical VaR/CVaR are monthly loss measures; semi-deviation is downside relative to zero.
- Goal programming: linear programming minimises weighted normalised unwanted deviations from annual arithmetic return and monthly mean absolute deviation (MAD). The return priority controls the relative objective weights. Return and MAD goals are soft; the investment budget and maximum asset weight are hard. MAD is not volatility. No promise of simultaneously meeting soft goals.
- Market data: fetches adjusted daily prices via yfinance only on request, then derives month-end-to-month-end returns from complete months. The current incomplete month is excluded. This is a separate data source, not an automatic extension of the class CSV. `HDFCBANK.NS` is explicitly HDFC Bank, not a guessed mapping of the original `HDFC` column. Yahoo data may be delayed, unavailable or revised. Verify ticker identities, data coverage and usage rights. This is not a real-time quote feed.
- Excel exports contain numerical tables and assumptions, with decimals for ratio values unless otherwise indicated. No PDF or embedded chart images; charts can be saved using the Plotly toolbar. Uploads are processed in memory and not written to disk. Do not upload sensitive data to a public deployment.

## Testing

```bash
python smoke_test.py
```

Run the original-data audit with your actual workbook:

```bash
python ml_audit_test.py "data/Divya_FA (1).xlsx"
python inspection_test.py
```

Synthetic tests cover data loading, all nine models, alternate probability cutoffs, temporal drift, exact peer benchmarks, future-data isolation, undefined metrics, predictions, risk measures, portfolio allocations, goal programming, monthly prices, Excel export and frontier layout. The original-data audit independently rebuilds annual peer labels and a bank-year lag join, refits the nine classifiers with manual standardisation, recomputes confusion-matrix metrics and pairwise AUC, integrates each ROC curve, checks decision tree leaf probabilities, feature rankings, threshold invariance, row order, missing peers, Excel outputs and future-data isolation. These numerical checks use the original workbook, not simulated project data. Plotly-specific tests and full Streamlit runtime require the installed application dependencies; live Yahoo requests are not tested offline. No synthetic project data is shipped.

## GitHub / Streamlit Community Cloud

Upload the code and hidden `.streamlit/config.toml` and `.gitignore` to your repository. Use `app.py` as the entry point when deploying to Streamlit Community Cloud. Choose Python 3.11 or 3.12 if available. Never commit `.venv`, caches, secrets or unapproved data. Raw XLSX and CSV files are ignored by default; only add files to Git if you have permission to redistribute them. Otherwise, users can upload their own compatible files through the sidebar. Verify data-provider terms before public deployment.

## Directory

- `app.py` — UI and workflow
- `model_inspection.py` — model ranking, feature rankings, confusion matrices and decision tree structure
- `inspection_test.py` — regression checks for model inspection
- `ml_audit_test.py` — independent verification against the original workbook
- `analytics.py` — financial calculations and model fitting
- `market_data.py` — optional Yahoo Finance integration
- `exports.py` — in-memory Excel reports
- `smoke_test.py` — synthetic regression tests
- `requirements.txt` — dependencies
- `.streamlit/config.toml` — default dark theme
- `data/README.md` — input file documentation

## FinSight: dynamic models and algorithmic trading

The sidebar includes five modules, without release badges. Install the updated requirements before launching. ARDL uses one bank at a time, complete consecutive annual series, common-sample BIC lag selection, OLS, at least three residual degrees of freedom, ADF with zero augmentation lags, and pairwise first-difference Granger tests. The sample is exploratory; bounds tests and ECM inference are not provided. Long-run multipliers are conditional on stable dynamics, not proof of cointegration. Mean lags are suppressed when weights are unsuitable.

Trading uses Yahoo Finance adjusted daily prices, selectable price/MA or MA/MA crossover, MACD, RSI and volume filters. Defaults follow the multi-ticker notebook. Signals are generated at close and executed at the next open; stop and take-profit triggers are close-based. Independent long/cash simulations use fractional shares and per-side fees, with no forced terminal liquidation. No live orders. Original datasets are not bundled; copy them from your existing repository or use sidebar uploads. Preserve your existing data directory when updating GitHub.

## Model inspection

The comparison offers either within-year pair-weighted AUC (default, ranking ability) or Youden J (classification balance at the selected cutoff). It distinguishes highest observed scores from a proven best model; ties have no unique leader, and different metrics may favour different models. There is no separate independent confirmation of the selected model. The persistence baseline is included to challenge the usefulness of complex classifiers. Each inspected model displays its feature ranking: absolute standardised coefficients and odds ratio per one-standard-deviation increase for logistic regression, and impurity importance for tree models. These quantities describe the final refitted models, not validation performance or causal effects, and should not be compared numerically across algorithms.

The Decision Tree inspector renders the final fitted tree, converting standardised split thresholds back to original ratio units and then percentage points for percentage features. Branches are labelled Yes (≤) and No (>), nodes show training sample counts and class-1 probability, and leaves use the same probability cutoff as the prediction form. Deep diagrams can be expanded using a depth control; the complete tree is always available as a node table. Excel exports include the actual tree nodes, per-model feature rankings and model comparison.

Run the model inspection checks after installing the requirements:

```bash
python inspection_test.py
```


## Course-material alignment (ML)

Reviewed lecture 3 (Logistic Regression), lecture 5 (Decision Tree), lecture 6 (Random Forest), and Group Project Guidelines (1).

- Lecture 3: binary classes, probability cutoff, confusion matrix, sensitivity, specificity, precision, F1, ROC/AUC, Youden index and odds ratios. Implemented. The slides demonstrate a random 80/20 split and stepwise logistic regression on a credit dataset. Here chronological expanding-window evaluation is intentional for prediction of later bank fiscal years (and provides 36 out-of-sample observations rather than 12 in a two-year holdout); regularised logistic regression is retained to avoid unstable stepwise selection in tiny training folds. The selected fixed cutoff is not automatically tuned on validation results.
- Lecture 5: CART uses Gini or entropy criteria, stopping criteria, visible split rules, terminal classes, counts, probabilities and variable importance. Implemented Gini CART, editable maximum depth and minimum leaf size, complete node table. The lecture's illustrative confusion matrix shows 9 TN and 3 FP; the correct specificity is 9/(9+3)=75%, as used by the app (one slide has a contradictory denominator).
- Lecture 6: bootstrap aggregation, random feature subsampling, tree-ensemble probabilities, class imbalance, variable importance and validation comparison. Implemented bootstrap random forest with sqrt feature sampling per split; number of trees, depth and leaf size are adjustable (200 trees and depth 3 are existing small-sample defaults, not the lecture's dataset-specific 150-tree settings). Forest probability is the average of tree probabilities, classified at the selected cutoff.
- The project rubric values comparing alternatives and selecting appropriate models. We show both AUC and Youden J, plus a simple persistence baseline; no universal winner is asserted when metrics disagree or results tie. The annual peer-average label and within-year paired AUC are project-specific choices for a panel of six banks, not a claim that the slides mandate them.
- The guidelines also request daily stock prices from January 2021 onward for the portfolio and daily-price distributed lag components, as well as bank-only algorithmic trading. These are separate from annual-data ML. Existing modules have been retained as previously scoped; the original portfolio CSV, annual-data ARDL and optional trading tickers are not a full verification of those daily-price requirements.

## Chart interpretations

The main charts across all five pages have concise, data-driven interpretations directly underneath. They update with the current banks, indicators, models, date ranges, portfolio settings or backtest results. These captions describe the plotted sample and do not alter the models, optimise extra objectives or imply future performance or causation. Run `python chart_insights_test.py` to verify the caption helpers; optionally supply the workbook and returns CSV paths to exercise the original project data.

## Aggregate ROC

The ROC comparison defaults to **Aggregate — all validation years** and retains the individual fiscal-year views. The aggregate curve is a positive/negative-pair-weighted average of the yearly ROC curves at common false-positive rates, preserving vertical jumps. Its trapezoidal area matches the existing aggregate AUC in the comparison table exactly up to floating-point precision. It is not a pooled ROC based on scores from different fitted models and does not use a common probability cutoff. Aggregate coordinates are included in the Excel download. Run `python aggregate_roc_test.py "data/Divya_FA (1).xlsx"` to check all nine actual-data curves and the interpolation edge cases.
