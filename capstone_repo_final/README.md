# AI for Finance capstone: how earnings-call language is reflected in stock prices

Question: does the tone of an earnings call (Loughran-McDonald dictionary, FinBERT) add information about the
60-day abnormal return after the call beyond the market's own announcement reaction, and does the signal survive
transaction costs? Type A (free application), individual project.

## Data (all public)
| Input | Source | Used for |
|---|---|---|
| 33,362 call transcripts, S&P 500 and large caps, 2005-2025 | Hugging Face `kurry/sp500_earnings_transcripts` (MIT) | text, call timestamp |
| Daily adjusted prices and volume | Yahoo Finance via `yfinance` | returns, liquidity proxy |
| Fama-French 5 factors and momentum, daily | Kenneth French Data Library | abnormal returns, alpha |
| Master dictionary 1993-2023 | Loughran-McDonald (sraf.nd.edu) | tone benchmark |
| FinBERT (`ProsusAI/finbert`) | Hugging Face | sentence sentiment |

## Run
`./run_all.sh` rebuilds every table in `results/` and every figure in `figures/`. Steps: `00_symbols`, `01_build_events`,
`04_returns_car`, `05_finbert`, `06_models`, `07_figures`. Seeds are fixed (`config.SEED`). Hardware used: 2 CPUs, no GPU.

## Design choices that matter (all information used at each decision date is available at that date)
* **Timing.** Call times are US Eastern (peaks at 8-11h and 17h). The signal day is the first trading day whose close is after the call ends (call time + 1 hour; unknown time = next day). The features use the close of that day, so a position is opened one trading day later (`LAG = 1`, close of signal day + 1) and the target is the abnormal return over the 60 trading days after that close.
* **Abnormal returns.** FF5 + momentum betas estimated on days t-250..t-30. Reaction (feature) = AR on the signal day.
* **Features.** Every feature is ranked against the events of the previous two years only (strictly earlier signal days; at least 60 past events, otherwise a neutral rank 0). No same-month or future events enter a rank. Winsorising limits for evaluation and the position size use data up to 2011 only.
* **Validation.** Expanding window, test years 2012-2025, 95-day embargo between training and test, hyperparameters tuned on the last 12 months of the training window. Monthly rank IC with Newey-West errors; paired tests compare the same model class with and without text variables (LightGBM, elastic net, OLS).
* **Portfolios.** Long if the prediction is above the 90th percentile of the previous 3 months' predictions, short below the 10th. 60-day holds. Every position has the same pre-specified size, 1/23 of capital (23 = expected open positions per decile leg from the 2006-2011 event rate); positions are never re-weighted, so turnover comes only from entries and exits. Average exposure per leg in the test period was about 1.8 times capital because event frequency grew after 2011; this is reported, not tuned. Costs: 10 bps one-way (sensitivity 0-50 bps). Headline return = factor-neutral abnormal return; the raw excess return and its FF5+momentum alpha are also reported.
* **FinBERT.** 6,000 calls with a Q&A split are drawn at random (`N_EVENTS`); the first 3,000 in random order are scored (`MAX_CALLS`, CPU limit); 2,670 are in the final sample and 1,873 in the 2014-2025 test. 25 random sentences per call, int8-quantised model. `run_all.sh` sets these values explicitly.
* **Reproducibility.** Versions are pinned in `requirements.txt` (Python 3.13). The transcript dataset is pinned to a Hugging Face commit and all raw files are checked against SHA-256 hashes (`src/download_data.py`). The Yahoo price snapshot used for the results is shipped in `data/interim/prices.parquet`, because Yahoo revises adjusted prices.

## Known limitations
Survivorship (Yahoo has no prices for delisted tickers, so 89 of 685 tickers drop out), adjusted-price volume as a size proxy, no analyst-based earnings surprise.
`02_fetch_eps.py` and `03_build_sue.py` build an optional EPS-based surprise (SEC XBRL) if you set `SEC_USER_AGENT="Your Name your@email"`; they were not run for the reported results.

## Price snapshot
`data/interim/prices_part1..4.parquet` are the Yahoo prices used for the results, split in four small files; `src/04_returns_car.py` joins them automatically.

## Google Colab
`capstone_colab.ipynb` runs the whole project in Colab. Mode `quick` (10-15 min) uses the files shipped in the zip (events, Yahoo price snapshot, FinBERT scores); mode `full` downloads the raw data, rebuilds the events and scores FinBERT again. Both modes were checked to give the same tables as the manuscript.
