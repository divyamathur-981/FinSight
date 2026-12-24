# Input data

Place original files in this directory:

- `Divya_FA (1).xlsx` (or `bank_fundamentals.xlsx`)
- `Divya Mathur.csv` (or `portfolio_returns.csv`)

Or upload either file using **Project data files** in the app sidebar. Uploading overrides a local file until cleared. Raw data is excluded from the ZIP and ignored by Git by default.

## Compatible workbook
Use the first sheet. Required columns: `Bank`, `Fiscal Year`, `ROA (%)`, `ROE (%)`, `NIM (%)`. The header may appear in the first five rows. Fiscal year should look like `FY2016-17`. Bank/year rows must be unique. Percentages are stored as decimal ratios: 1.5% is 0.015. ML additionally supports prior-year `Cost-to-Income (%)`, `GNPA (%)`, `NNPA (%)`, `CRAR (%)`, `CET1 (%)`, `Loan-to-Deposit (%)`, and `LCR (%)`. Other numeric columns can appear in the bank dashboard. The ML peer-relative benchmark requires exactly six distinct banks with all six actual target values present in a target year; incomplete years are excluded. At least four usable target years and both historical training classes are required. Consecutive prior-year rows and observed predictors are required; do not fill missing target values.

## Compatible returns CSV
`Date` plus two or more stock columns with decimal simple monthly returns. Dates should be first-of-month labels (e.g. `01-10-2021` in DD-MM-YYYY format). At least 12 consecutive months, no missing values, no duplicate dates, and returns greater than -100%. Additional dates not at month start are excluded and counted; review this before relying on results. Use updated market data separately via the Stock Portfolio source selector if desired.

Only redistribute data with appropriate permissions.
