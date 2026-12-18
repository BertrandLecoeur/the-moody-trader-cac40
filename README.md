# The Moody Trader

**A historical machine-learning lab for the CAC 40.**

The project asks whether financial indicators and everyday context add useful information when estimating the CAC 40 return on the next trading session.

## Explore the app

- **Overview:** research question, data coverage, sources, and chronological split.
- **Models:** compare LASSO, a decision tree, random forest, and XGBoost with simple benchmarks.
- **History:** filter past sessions by weather, holidays, season, moon phase, school holidays, and market volatility.
- **What-if lab:** replay a past session and see how a fitted model responds when one input changes.

## Main finding

For the 2019–2020 validation period, none of the tested models beats the historical-mean benchmark for next-session signed returns. LASSO matches that benchmark because all its fitted coefficients are zero at the selected setting. This is a useful negative result: the tested inputs did not add predictive value in this setup.

## Data and method

The dataset contains 4,706 CAC 40 sessions from 7 August 2007 to 31 December 2025. Nineteen financial indicators are built from seven market series. Context variables cover Paris weather, French public holidays, seasons, lunar phases, Zone C school holidays, and selected interactions.

Dates are kept in chronological order: training through 2018, validation in 2019–2020, then a 2021–2025 walk-forward backtest. The latter was examined during earlier project iterations, so it is not described as an untouched final test.

## Run locally

Use Python 3.12. In PowerShell, from this folder, run: py -3.12 -m venv .venv, then .\.venv\Scripts\Activate.ps1, then python -m pip install -r requirements.txt, then python -m streamlit run app.py.

Keep the three CSV files beside app.py: dataset_moody_trader_indicateurs_financiers.csv, resultats_comparaison_modeles_cours.csv, and backtest_predictions_cours.csv.

## Sources and limits

Market data: Yahoo Finance and STOXX (VSTOXX). Weather: Open-Meteo ERA5. Public holidays and school calendars: French open data. Moon phases: U.S. Naval Observatory.

The app uses historical data only; it does not fetch current prices, weather forecasts, or news. The what-if page is a replay, not a live forecast. Results show predictive performance or historical association, not causation or investment advice.