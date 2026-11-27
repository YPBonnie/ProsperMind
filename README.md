# ProsperMind: a paper-trading ML experiment
ProsperMind — a public stock bot repository.

Predicts which stocks are most likely to finish the **next trading day in the top 10%** of a ~100-stock universe. It backtests that prediction honestly and keeps a daily paper-trading log.

**Educational only. Not financial advice. Don't trade real money on it until the paper log beats random picks for at least 20 trading days.**

## Setup (one time)

```bash
pip install yfinance lightgbm scikit-learn pandas numpy plotly torch
```

## Run it every trading day, after the 4pm ET close

```bash
python stockbot.py
```

The first run takes a few minutes. It downloads 5 years of data and trains 12 or more walk-forward models. Then open `output/report.html` in a browser.

Each run:
1. Downloads fresh daily prices from Yahoo Finance.
2. Re-runs the walk-forward backtest (the model is always tested on data it never saw).
3. Picks the top 5 stocks for the next day.
4. Adds those picks to `output/paper_trades.csv` and fills in the results of earlier picks.
5. Rebuilds the dashboard: `output/report.html`.

## Options

| Flag | Default | Meaning |
| --- | --- | --- |
| `--tickers file.txt` | built-in list | your own universe, one ticker per line |
| `--years` | 5 | years of history |
| `--top-k` | 5 | picks per day |
| `--cost-bps` | 5 | trading cost per side, in basis points |
| `--step` | 63 | retrain every N trading days |
| `--demo` | off | synthetic data, no internet (tests the code only) |
| `--no-lstm` | off | gradient boosting only (faster) |
| `--lstm-epochs` | 3 | LSTM training passes per retrain |
| `--lstm-window` | 750 | LSTM trains on the most recent N trading days |

## Two models

- **Gradient boosting (LightGBM)** scores each stock from its features on the latest day.
- **LSTM (PyTorch)** reads the last 20 trading days of the same features for each stock.

Each model gives a **confidence**: its estimated probability that the stock finishes the next day in the top 10%. The report shows both models' picks side by side, flags stocks both models agree on, and charts whether each model's confidence matches reality.

## How to read the results

- **Model vs random picks** is the key comparison. If the model doesn't beat random, there's no edge.
- **AUC above 0.5** means the ranking has some information. It does not mean the strategy makes money. Volatile stocks land in both the top and bottom 10% more often.
- **Days ≥ +10%** shows how rarely a day actually reaches that goal.
- **The paper log is the real test.** Backtests flatter strategies: survivorship bias, idealized close-to-close fills, no taxes.

## Ideas to improve it

- Add earnings dates, news sentiment or short-interest data. These are the real drivers of big moves.
- Change the target: predicted return (regression) or open-to-close returns.
- Use a larger universe (all of the S&P 500) with a liquidity filter.
- Use position sizing based on predicted volatility.
