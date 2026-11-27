#!/usr/bin/env python3
"""
prospermind.py - a paper-trading experiment: can ML pick tomorrow's top movers?

Pipeline
  1. Data      daily OHLCV from Yahoo Finance (yfinance) for a stock universe + SPY
  2. Features  momentum, volatility, volume spikes, gaps, RSI, distance from highs, market context
  3. Label     1 if a stock's next-day return is in the TOP 10% of the universe that day
  4. Models    two models side by side, each giving a confidence (probability) per stock:
               a) gradient boosting (LightGBM; falls back to scikit-learn) on today's features
               b) an LSTM neural network (PyTorch) on the last 20 days of features
                  (skipped with a note if PyTorch isn't installed)
  5. Backtest  walk-forward: train on the past only, test the next quarter, roll forward
  6. Picks     train on all history, rank the latest day, pick the top K
  7. Paper log append today's picks to paper_trades.csv; fill in results on later runs
  8. Report    report.html - a dashboard + written summary you can open in a browser

This is an educational tool, not financial advice. Run it daily for a few weeks
WITHOUT real money and see whether the picks beat the baselines.

Usage
  pip install yfinance lightgbm scikit-learn pandas numpy plotly torch
  python prospermind.py                      # default universe, 5 years of data
  python prospermind.py --tickers my.txt     # one ticker per line
  python prospermind.py --demo               # synthetic random-walk data (no internet; tests the code)
  python prospermind.py --no-lstm            # gradient boosting only (faster)
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ~100 liquid US stocks across sectors, plus some high-volatility names.
DEFAULT_TICKERS = """
AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD INTC QCOM MU ORCL CRM ADBE NFLX
CSCO IBM NOW UBER SHOP PLTR SNOW CRWD PANW NET DDOG MDB ZS ABNB
JPM BAC WFC GS MS C SCHW V MA PYPL SQ COIN HOOD SOFI AXP
UNH JNJ PFE MRK ABBV LLY BMY AMGN GILD MRNA BNTX REGN VRTX ISRG
XOM CVX COP OXY SLB HAL DVN FCX NEM
WMT COST TGT HD LOW NKE SBUX MCD DIS CMG LULU
BA CAT DE GE HON LMT RTX UPS FDX
F GM RIVN LCID NIO
T VZ TMUS
GME AMC MARA RIOT SMCI ARM DKNG RBLX ROKU AFRM UPST
""".split()

MARKET = "SPY"

FEATURES = [
    "r1", "r5", "r20", "vol20", "vol_ratio", "gap", "range", "rsi14",
    "dist_high", "dist_low", "log_dollar_vol", "mkt_r1", "mkt_r5", "rel_r5",
    "rank_r1", "rank_r5", "rank_vol_ratio", "rank_vol20",
]

FEATURE_LABELS = {
    "r1": "1-day return", "r5": "5-day return", "r20": "20-day return",
    "vol20": "20-day volatility", "vol_ratio": "Volume vs 20-day avg",
    "gap": "Overnight gap", "range": "Intraday range", "rsi14": "RSI (14)",
    "dist_high": "Distance from 52w high", "dist_low": "Distance from 52w low",
    "log_dollar_vol": "Dollar volume (log)", "mkt_r1": "SPY 1-day return",
    "mkt_r5": "SPY 5-day return", "rel_r5": "5-day return vs SPY",
    "rank_r1": "Rank: 1-day return", "rank_r5": "Rank: 5-day return",
    "rank_vol_ratio": "Rank: volume spike", "rank_vol20": "Rank: volatility",
}


# ----------------------------------------------------------------------------- data
def load_yahoo(tickers: list[str], years: int) -> pd.DataFrame:
    import yfinance as yf

    syms = sorted(set(tickers) | {MARKET})
    print(f"Downloading {len(syms)} tickers, {years}y of daily data from Yahoo Finance...")
    raw = yf.download(syms, period=f"{years}y", auto_adjust=True, group_by="ticker",
                      threads=True, progress=False)
    frames = []
    for s in syms:
        try:
            d = raw[s].copy()
        except KeyError:
            continue
        d = d.dropna(subset=["Close"])
        if len(d) < 300:
            print(f"  skipping {s}: only {len(d)} rows")
            continue
        d["ticker"] = s
        frames.append(d.reset_index())
    if not frames:
        sys.exit("No data downloaded. Check your internet connection or ticker list.")
    df = pd.concat(frames, ignore_index=True)
    df.columns = [str(c).lower() for c in df.columns]
    df = df.rename(columns={"index": "date"})
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df[["date", "ticker", "open", "high", "low", "close", "volume"]]


def load_demo(n_tickers: int = 80, days: int = 900, seed: int = 7) -> pd.DataFrame:
    """Synthetic fat-tailed random walks. There is NO real signal in this data -
    it only exercises the code. A good backtest on it would mean a bug (leakage)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    mkt = rng.standard_t(4, days) * 0.008 + 0.0003
    frames = []
    names = [MARKET] + [f"DEMO{i:02d}" for i in range(n_tickers)]
    for i, s in enumerate(names):
        beta = 1.0 if s == MARKET else rng.uniform(0.5, 1.8)
        idio = 0.0 if s == MARKET else rng.uniform(0.01, 0.05)
        r = beta * mkt + rng.standard_t(3, days) * idio * 0.6
        close = 50 * np.exp(np.cumsum(r))
        open_ = close / np.exp(r) * np.exp(rng.normal(0, idio / 3, days))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, idio / 2, days)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, idio / 2, days)))
        vol = rng.lognormal(14, 0.5, days) * (1 + 20 * np.abs(r))
        frames.append(pd.DataFrame({"date": dates, "ticker": s, "open": open_, "high": high,
                                    "low": low, "close": close, "volume": vol}))
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------- features
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def build_features(px: pd.DataFrame) -> pd.DataFrame:
    px = px.sort_values(["ticker", "date"]).copy()
    g = px.groupby("ticker", group_keys=False)
    px["r1"] = g["close"].pct_change()
    px["r5"] = g["close"].pct_change(5)
    px["r20"] = g["close"].pct_change(20)
    px["vol20"] = g["r1"].transform(lambda s: s.rolling(20).std())
    px["vol_ratio"] = px["volume"] / g["volume"].transform(lambda s: s.rolling(20).mean())
    px["gap"] = px["open"] / g["close"].shift(1) - 1
    px["range"] = (px["high"] - px["low"]) / px["close"]
    px["rsi14"] = g["close"].transform(rsi)
    px["dist_high"] = px["close"] / g["close"].transform(lambda s: s.rolling(252, min_periods=60).max()) - 1
    px["dist_low"] = px["close"] / g["close"].transform(lambda s: s.rolling(252, min_periods=60).min()) - 1
    px["log_dollar_vol"] = np.log1p(g.apply(lambda d: (d["close"] * d["volume"]).rolling(20).mean()))
    # Target: next trading day's close-to-close return (what you'd earn buying at today's close).
    px["fwd"] = g["close"].shift(-1) / px["close"] - 1
    px["next_date"] = g["date"].shift(-1)

    mkt = px[px.ticker == MARKET][["date", "r1", "r5"]].rename(columns={"r1": "mkt_r1", "r5": "mkt_r5"})
    df = px[px.ticker != MARKET].merge(mkt, on="date", how="left")
    df["rel_r5"] = df["r5"] - df["mkt_r5"]
    for c in ["r1", "r5", "vol_ratio", "vol20"]:
        df[f"rank_{c}"] = df.groupby("date")[c].rank(pct=True)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    # Label: top 10% of next-day returns across the universe that day.
    df["fwd_rank"] = df.groupby("date")["fwd"].rank(pct=True)
    df["label"] = (df["fwd_rank"] >= 0.9).astype(int)
    return df


# ----------------------------------------------------------------------------- model
def make_model():
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31,
                              min_child_samples=200, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03,
                                              min_samples_leaf=200, l2_regularization=1.0)


def feature_importance(model) -> pd.Series:
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=FEATURES, dtype=float)
        return (imp / imp.sum()).sort_values(ascending=False)
    return pd.Series(dtype=float)




# ----------------------------------------------------------------------------- LSTM model
MODELS = {"gbm": "Gradient boosting", "lstm": "LSTM"}
MODEL_COLORS = {"gbm": "#257de0", "lstm": "#f47230"}
SEQ_LEN = 20  # trading days of history the LSTM sees for each prediction


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def build_sequences(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Turn each (ticker, date) row into the last SEQ_LEN days of features for that ticker.
    Rows without a full SEQ_LEN-day history are dropped, so both models score the same rows."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    X = df[FEATURES].to_numpy(np.float32)
    keep, windows = [], []
    for _, idx in df.groupby("ticker", sort=False).indices.items():
        idx = np.sort(idx)
        if len(idx) < SEQ_LEN:
            continue
        w = np.lib.stride_tricks.sliding_window_view(X[idx], (SEQ_LEN, X.shape[1]))[:, 0]
        windows.append(w)
        keep.append(idx[SEQ_LEN - 1:])
    rows = np.concatenate(keep)
    seqs = np.ascontiguousarray(np.concatenate(windows), dtype=np.float32)
    return df.loc[rows].reset_index(drop=True), seqs


def fit_lstm(seqs: np.ndarray, y: np.ndarray, epochs: int, hidden: int = 32, seed: int = 0):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d = seqs.shape[2]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(d, hidden, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.head = nn.Linear(hidden, 1)
            self.register_buffer("mu", torch.zeros(d))
            self.register_buffer("sd", torch.ones(d))

        def forward(self, x):
            x = ((x - self.mu) / self.sd).clamp(-5, 5)   # standardize with training stats, tame outliers
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1])).squeeze(-1)

    net = Net()
    last = seqs[:, -1, :]
    net.mu.copy_(torch.from_numpy(np.nanmean(last, 0)))
    net.sd.copy_(torch.from_numpy(np.nanstd(last, 0) + 1e-6))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    loss_fn = nn.BCEWithLogitsLoss()
    yt = y.astype(np.float32)
    net.train()
    for _ in range(epochs):
        perm = rng.permutation(len(yt))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            loss = loss_fn(net(torch.from_numpy(seqs[b])), torch.from_numpy(yt[b]))
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    return net


def predict_lstm(net, seqs: np.ndarray) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), 4096):
            out.append(torch.sigmoid(net(torch.from_numpy(seqs[i:i + 4096]))).numpy())
    return np.concatenate(out) if out else np.array([])


def lstm_train_mask(dates: pd.Series, cutoff, window_days: int, all_dates: np.ndarray):
    """Training rows for the LSTM: labels known before `cutoff`, limited to the most recent
    `window_days` trading days so each retrain stays fast on a laptop CPU."""
    past = all_dates[all_dates < cutoff]
    start = past[-window_days] if len(past) > window_days else past[0]
    return (dates < cutoff) & (dates >= start)


# ----------------------------------------------------------------------------- walk-forward
def walk_forward(df: pd.DataFrame, seqs: np.ndarray, min_train_days: int, step_days: int,
                 models: list[str], lstm_epochs: int, lstm_window: int) -> pd.DataFrame:
    has_label = df["fwd"].notna().to_numpy()
    hist = df[has_label]
    hist_seqs = seqs[has_label]
    dates = np.sort(hist["date"].unique())
    if len(dates) <= min_train_days + 20:
        sys.exit(f"Not enough history: {len(dates)} days (need > {min_train_days + 20}).")
    out = []
    starts = list(range(min_train_days, len(dates), step_days))
    for k, i in enumerate(starts, 1):
        test_dates = dates[i:i + step_days]
        cutoff = dates[i - 1]  # labels use the next day, so leave a one-day gap
        train_mask = (hist["date"] < cutoff).to_numpy()
        test_mask = hist["date"].isin(test_dates).to_numpy()
        test = hist[test_mask].copy()
        m = make_model()
        m.fit(hist.loc[train_mask, FEATURES], hist.loc[train_mask, "label"])
        test["prob_gbm"] = m.predict_proba(test[FEATURES])[:, 1]
        if "lstm" in models:
            lm = lstm_train_mask(hist["date"], cutoff, lstm_window, dates).to_numpy()
            net = fit_lstm(hist_seqs[lm], hist["label"].to_numpy()[lm], lstm_epochs, seed=k)
            test["prob_lstm"] = predict_lstm(net, hist_seqs[test_mask])
        out.append(test)
        print(f"  fold {k}/{len(starts)}: train to {pd.Timestamp(cutoff).date()}, "
              f"test {pd.Timestamp(test_dates[0]).date()} - {pd.Timestamp(test_dates[-1]).date()}", flush=True)
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- backtest
def perf_stats(r: pd.Series) -> dict:
    eq = (1 + r).cumprod()
    return {
        "total_return": eq.iloc[-1] - 1,
        "avg_day": r.mean(),
        "win_rate": (r > 0).mean(),
        "days_10pct": (r >= 0.10).mean(),
        "days_minus10pct": (r <= -0.10).mean(),
        "best_day": r.max(),
        "worst_day": r.min(),
        "max_drawdown": (eq / eq.cummax() - 1).min(),
        "sharpe": r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan,
    }


def calibration(pred: pd.DataFrame, col: str, bins: int = 10) -> pd.DataFrame:
    """Group predictions into equal-size confidence buckets and compare the average
    confidence with how often the stock really finished in the top 10%."""
    q = pd.qcut(pred[col].rank(method="first"), bins, labels=False)
    return pred.groupby(q).agg(confidence=(col, "mean"), actual=("label", "mean"), n=("label", "size"))


def backtest(pred: pd.DataFrame, top_k: int, cost: float, models: list[str], seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for d, g in pred.groupby("date"):
        row = {"date": d}
        for mk in models:
            picks = g.nlargest(top_k, f"prob_{mk}")
            row[mk] = picks["fwd"].mean() - cost
            row[f"hit_{mk}"] = picks["label"].mean()
        rand = g.sample(min(top_k, len(g)), random_state=int(rng.integers(1e9)))
        row["random"] = rand["fwd"].mean() - cost
        row["all_stocks"] = g["fwd"].mean()   # buy-and-hold equal weight, no daily trading cost
        rows.append(row)
    bt = pd.DataFrame(rows).set_index("date").sort_index()

    from sklearn.metrics import roc_auc_score
    summary = {k: perf_stats(bt[k]) for k in models + ["random", "all_stocks"]}
    summary["auc"] = {mk: roc_auc_score(pred["label"], pred[f"prob_{mk}"]) for mk in models}
    summary["precision_at_k"] = {mk: bt[f"hit_{mk}"].mean() for mk in models}
    summary["calibration"] = {mk: calibration(pred, f"prob_{mk}") for mk in models}
    summary["n_days"] = len(bt)
    summary["start"], summary["end"] = bt.index.min(), bt.index.max()
    return bt, summary


# ----------------------------------------------------------------------------- live picks + paper log
def todays_picks(df: pd.DataFrame, seqs: np.ndarray, top_k: int, models: list[str],
                 lstm_epochs: int, lstm_window: int):
    has_label = df["fwd"].notna().to_numpy()
    hist = df[has_label]
    last = df["date"].max()
    today_mask = (df["date"] == last).to_numpy()
    today = df[today_mask].copy()

    m = make_model()
    m.fit(hist[FEATURES], hist["label"])
    today["prob_gbm"] = m.predict_proba(today[FEATURES])[:, 1]
    if "lstm" in models:
        dates = np.sort(hist["date"].unique())
        lm = lstm_train_mask(hist["date"], dates[-1] + np.timedelta64(1, "D"), lstm_window, dates).to_numpy()
        net = fit_lstm(seqs[has_label][lm], hist["label"].to_numpy()[lm], lstm_epochs, seed=99)
        today["prob_lstm"] = predict_lstm(net, seqs[today_mask])

    cols = ["date", "ticker", "close", "r1", "r5", "vol_ratio"] + [f"prob_{mk}" for mk in models]
    picks = {mk: today.nlargest(top_k, f"prob_{mk}")[cols].rename(columns={f"prob_{mk}": "prob"})
             for mk in models}
    return picks, feature_importance(m), today


def update_paper_log(path: str, picks: dict, px: pd.DataFrame, cost: float) -> pd.DataFrame:
    cols = ["signal_date", "model", "ticker", "prob", "entry_close", "exit_date", "exit_close", "ret_net"]
    log = pd.read_csv(path, parse_dates=["signal_date", "exit_date"]) if os.path.exists(path) \
        else pd.DataFrame(columns=cols)
    if "model" not in log.columns:          # logs from the single-model version were gradient boosting
        log.insert(1, "model", "gbm")
    log = log[cols]
    # 1) Fill in results for earlier picks whose next trading day has now closed.
    closes = px.set_index(["ticker", "date"])["close"].sort_index()
    for i, r in log[log["exit_close"].isna()].iterrows():
        try:
            later = closes.loc[r["ticker"]]
            later = later[later.index > r["signal_date"]]
        except KeyError:
            continue
        if len(later):
            log.at[i, "exit_date"] = later.index[0]
            log.at[i, "exit_close"] = later.iloc[0]
            log.at[i, "ret_net"] = later.iloc[0] / r["entry_close"] - 1 - cost
    # 2) Append today's picks once per signal date and model.
    for mk, p in picks.items():
        sig = p["date"].iloc[0]
        if not ((log["signal_date"] == sig) & (log["model"] == mk)).any():
            new = pd.DataFrame({"signal_date": p["date"], "model": mk, "ticker": p["ticker"],
                                "prob": p["prob"].round(4), "entry_close": p["close"].round(4),
                                "exit_date": pd.NaT, "exit_close": np.nan, "ret_net": np.nan})
            log = pd.concat([log, new], ignore_index=True)
    log.to_csv(path, index=False)
    return log


# ----------------------------------------------------------------------------- report
CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f4;--text-primary:#191919;
--text-secondary:#666666;--border:#e4e4e0;--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;
--good:#008a17;--critical:#d92d2e}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;--border:#333333;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--good:#0aac23;--critical:#eb6263}}
body{margin:0;background:var(--surface-1);color:var(--text-primary);
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.viz-root{max-width:1040px;margin:0 auto;padding:28px 20px 60px;background:var(--surface-1)}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 8px}
.sub{color:var(--text-secondary);margin:0 0 20px}
.banner{border:1px solid var(--border);border-left:4px solid var(--critical);background:var(--surface-2);
padding:12px 16px;border-radius:6px;margin:16px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:16px 0}
.tile{border:1px solid var(--border);border-radius:8px;padding:14px 16px;background:var(--surface-1)}
.tile .k{color:var(--text-secondary);font-size:13px}.tile .v{font-size:26px;font-weight:600;margin-top:2px}
.tile .n{color:var(--text-secondary);font-size:12px;margin-top:2px}
.swatch{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:0}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:500}
td.l,th.l{text-align:left}
.chart{border:1px solid var(--border);border-radius:8px;padding:8px;margin:8px 0}
p.note{color:var(--text-secondary);font-size:13px}
ul{padding-left:20px}li{margin:4px 0}
"""


def pct(x, d=1):
    return "—" if pd.isna(x) else f"{x * 100:+.{d}f}%"


def pct0(x, d=1):
    return "—" if pd.isna(x) else f"{x * 100:.{d}f}%"


def plot_html(fig) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False,
                       config={"displaylogo": False, "responsive": True})


def base_layout(fig, height=360, ytitle=""):
    fig.update_layout(
        height=height, margin=dict(l=56, r=16, t=16, b=40), template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system,Segoe UI,Roboto,sans-serif", size=13, color="#666666"),
        hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0),
        yaxis=dict(title=ytitle, gridcolor="rgba(128,128,128,0.18)", zeroline=False),
        xaxis=dict(gridcolor="rgba(0,0,0,0)", showline=True, linecolor="rgba(128,128,128,0.4)"),
    )
    return fig


def swatch(mk):
    return f'<span class="swatch" style="background:{MODEL_COLORS[mk]}"></span>'


def build_report(out_html, bt, summary, picks, imp, log, args, cost, demo, today, models, lstm_note):
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs

    rnd, allst = summary["random"], summary["all_stocks"]
    eq = (1 + bt[models + ["random", "all_stocks"]]).cumprod() * 100.0

    # Chart 1: $100 growth for each model vs the two baselines, direct-labelled at the line ends.
    f1 = go.Figure()
    series = [(mk, f"{MODELS[mk]} picks", MODEL_COLORS[mk], "solid") for mk in models] + [
        ("random", "Random picks", "#9c9c9c", "dot"), ("all_stocks", "Hold all stocks", "#00b894", "solid")]
    # End labels: nudge apart so close values don't overlap.
    ends = eq.iloc[-1].sort_values()
    gap = (eq.max().max() - eq.min().min()) * 0.05
    label_y, prev = {}, -np.inf
    for key, v in ends.items():
        label_y[key] = prev = max(v, prev + gap)
    for key, name, color, dash in series:
        f1.add_trace(go.Scatter(x=eq.index, y=eq[key], name=name, mode="lines",
                                line=dict(color=color, width=2, dash=dash),
                                hovertemplate="%{y:$,.2f}<extra>" + name + "</extra>"))
        f1.add_annotation(x=eq.index[-1], y=label_y[key], text=f"${eq[key].iloc[-1]:,.0f}",
                          showarrow=False, xanchor="left", xshift=6, font=dict(size=12, color="#191919"))
    base_layout(f1, 400, "Value of $100")
    f1.update_layout(margin=dict(r=60))

    # Chart 2: confidence check - when a model said "more likely", was it right more often?
    f2 = go.Figure()
    top = 0
    for mk in models:
        c = summary["calibration"][mk]
        top = max(top, c["confidence"].max(), c["actual"].max())
        f2.add_trace(go.Scatter(
            x=c["confidence"] * 100, y=c["actual"] * 100, name=MODELS[mk], mode="lines+markers",
            line=dict(color=MODEL_COLORS[mk], width=2), marker=dict(size=9, line=dict(color="#ffffff", width=2)),
            customdata=c["n"], hovertemplate="Model said %{x:.1f}%<br>Actually hit %{y:.1f}%<br>%{customdata:,} predictions"
                                             "<extra>" + MODELS[mk] + "</extra>"))
    lim = top * 100 * 1.1
    f2.add_trace(go.Scatter(x=[0, lim], y=[0, lim], mode="lines", name="Perfectly calibrated",
                            line=dict(color="#9c9c9c", width=1, dash="dot"), hoverinfo="skip"))
    f2.add_hline(y=10, line=dict(color="rgba(128,128,128,0.5)", width=1))
    f2.add_annotation(x=lim, y=10, text="10% base rate", showarrow=False, xanchor="right", yanchor="bottom",
                      font=dict(size=12, color="#666666"))
    base_layout(f2, 360, "Actually finished in top 10% (%)")
    f2.update_layout(hovermode="closest", xaxis_title="Model confidence (%) - 10 equal-size groups")
    f2.update_xaxes(range=[0, lim])
    f2.update_yaxes(range=[0, lim])

    # Chart 3: distribution of daily net returns for each model, with the 10% goal marked.
    f3 = go.Figure()
    for mk in models:
        f3.add_trace(go.Histogram(x=bt[mk] * 100, nbinsx=60, name=MODELS[mk], opacity=0.65,
                                  marker=dict(color=MODEL_COLORS[mk]),
                                  hovertemplate="%{x}%: %{y} days<extra>" + MODELS[mk] + "</extra>"))
    f3.add_vline(x=10, line=dict(color="#191919", width=1, dash="dot"))
    f3.add_annotation(x=10, yref="paper", y=1, text="Your +10% goal", showarrow=False,
                      xanchor="left", xshift=4, font=dict(size=12, color="#191919"))
    f3.add_vline(x=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
    base_layout(f3, 300, "Number of days")
    f3.update_layout(hovermode="closest", barmode="overlay", bargap=0.04,
                     xaxis_title="Daily net return of each model's top picks (%)")

    # Chart 4: gradient-boosting feature importance.
    imp_top = imp.head(10)[::-1]
    f4 = go.Figure(go.Bar(x=imp_top.values * 100, y=[FEATURE_LABELS.get(i, i) for i in imp_top.index],
                          orientation="h", marker=dict(color=MODEL_COLORS["gbm"]),
                          hovertemplate="%{y}: %{x:.1f}% of splits<extra></extra>"))
    base_layout(f4, 340, "")
    f4.update_layout(hovermode="closest", xaxis_title="Share of model splits (%)", bargap=0.35)

    # Chart 5: stocks down more than 20% over the past 5 trading days.
    drops = today[today["r5"] <= -0.20].sort_values("r5", ascending=False)
    picked_by = {}
    for mk in models:
        for t in picks[mk]["ticker"]:
            picked_by.setdefault(t, []).append(MODELS[mk])
    prob_cols = [f"prob_{mk}" for mk in models]
    if len(drops):
        f5 = go.Figure()
        for is_pick, name, color in [(False, "Not picked", "#9c9c9c"), (True, "Picked by a model", "#191919")]:
            d = drops[drops["ticker"].isin(picked_by.keys()) == is_pick]
            if not len(d):
                continue
            hover = "<b>%{y}</b><br>5-day: %{x:.1f}%<br>1-day: %{customdata[0]:.1f}%"
            for j, mk in enumerate(models, 1):
                hover += f"<br>{MODELS[mk]} confidence: %{{customdata[{j}]:.1f}}%"
            f5.add_trace(go.Bar(
                x=d["r5"] * 100, y=d["ticker"], orientation="h", name=name,
                marker=dict(color=color, line=dict(color="#ffffff", width=2)),
                customdata=np.c_[d["r1"] * 100, d[prob_cols].to_numpy() * 100],
                text=[f"{v * 100:.1f}%" for v in d["r5"]], textposition="outside",
                textfont=dict(color="#191919", size=12), cliponaxis=False,
                hovertemplate=hover + "<extra></extra>"))
        base_layout(f5, max(220, 34 * len(drops) + 90), "")
        f5.update_layout(hovermode="closest", barmode="overlay", bargap=0.3,
                         xaxis_title="5-day return (%)", margin=dict(l=70, r=16, t=48),
                         yaxis=dict(categoryorder="array", categoryarray=list(drops["ticker"])))
        f5.update_xaxes(range=[min(drops["r5"].min() * 100 * 1.18, -25), 0])
        head = "".join(f"<th>{MODELS[mk]} confidence</th>" for mk in models)
        drop_rows = ""
        for r in drops.sort_values("r5").itertuples():
            who = ", ".join(picked_by.get(r.ticker, [])) or "—"
            confs = "".join(f"<td>{pct0(getattr(r, f'prob_{mk}'))}</td>" for mk in models)
            drop_rows += (f"<tr><td>{html.escape(r.ticker)}</td><td>${r.close:,.2f}</td><td>{pct(r.r5)}</td>"
                          f"<td>{pct(r.r1)}</td>{confs}<td class='l'>{html.escape(who)}</td></tr>")
        drops_html = (f"<div class=\"chart\">{plot_html(f5)}</div>"
                      f"<table><tr><th>Ticker</th><th>Last close</th><th>5-day</th><th>1-day</th>{head}"
                      f"<th class='l'>Picked by</th></tr>{drop_rows}</table>")
    else:
        drops_html = "<p>No stock in the universe fell more than 20% over the past 5 trading days.</p>"
    n_drops = len(drops)

    # Today's picks, both models side by side.
    k = args.top_k
    picks_head = "".join(f"<th class='l'>{swatch(mk)}{MODELS[mk]}</th><th>Confidence</th>" for mk in models)
    picks_rows = ""
    for i in range(k):
        cells = ""
        for mk in models:
            p = picks[mk].iloc[i] if i < len(picks[mk]) else None
            cells += ("<td class='l'>—</td><td>—</td>" if p is None else
                      f"<td class='l'><b>{html.escape(p['ticker'])}</b> ${p['close']:,.2f}</td><td>{pct0(p['prob'])}</td>")
        picks_rows += f"<tr><td>{i + 1}</td>{cells}</tr>"
    agree = sorted(set.intersection(*(set(picks[mk]["ticker"]) for mk in models))) if len(models) > 1 else []
    if len(models) > 1:
        agree_txt = (f"<p><b>Both models pick:</b> {', '.join(agree)}. Agreement between two different methods "
                     f"is a stronger signal than either model alone.</p>" if agree else
                     "<p><b>The two models agree on no stock today</b> - treat every pick as low-conviction.</p>")
    else:
        agree_txt = ""

    # Verdict and summary tiles.
    best = max(models, key=lambda mk: summary[mk]["total_return"])
    beats_hold = summary[best]["sharpe"] > allst["sharpe"]
    verdict = (f"Best model: <b>{MODELS[best]}</b>, {pct(summary[best]['total_return'])} after costs, vs "
               f"{pct(rnd['total_return'])} for random picks and {pct(allst['total_return'])} for holding all stocks. "
               + ("It also beat buy-and-hold on risk-adjusted return (Sharpe)." if beats_hold else
                  "Neither model beat buy-and-hold on risk-adjusted return (Sharpe)."))
    tiles = ""
    for mk in models:
        s = summary[mk]
        tiles += (f'<div class="tile"><div class="k">{swatch(mk)}{MODELS[mk]} total return</div>'
                  f'<div class="v">{pct(s["total_return"])}</div><div class="n">AUC {summary["auc"][mk]:.3f} · '
                  f'top-10% hit rate {pct0(summary["precision_at_k"][mk])} · Sharpe {s["sharpe"]:.2f}</div></div>')
    tiles += (f'<div class="tile"><div class="k">Random picks</div><div class="v">{pct(rnd["total_return"])}</div>'
              f'<div class="n">top-10% hit rate 10% by chance</div></div>'
              f'<div class="tile"><div class="k">Hold all stocks</div><div class="v">{pct(allst["total_return"])}</div>'
              f'<div class="n">Sharpe {allst["sharpe"]:.2f} · max drawdown {pct(allst["max_drawdown"])}</div></div>')

    data_note = ("SYNTHETIC DEMO DATA - random walks with no real signal. These numbers only show the code works."
                 if demo else f"Yahoo Finance daily data, {args.years}y history, "
                              f"{bt.shape[0]} out-of-sample trading days.")

    def stat_row(name, s):
        return (f"<tr><td>{name}</td><td>{pct(s['total_return'])}</td><td>{pct(s['avg_day'], 2)}</td>"
                f"<td>{pct0(s['win_rate'])}</td><td>{pct0(s['days_10pct'], 1)}</td>"
                f"<td>{pct0(s['days_minus10pct'], 1)}</td><td>{pct(s['worst_day'])}</td>"
                f"<td>{pct(s['max_drawdown'])}</td><td>{s['sharpe']:.2f}</td></tr>")
    stat_rows = "".join(stat_row(f"{MODELS[mk]} top picks", summary[mk]) for mk in models) + \
        stat_row("Random picks", rnd) + stat_row("Hold all stocks", allst)

    # Paper-trading log.
    done = log.dropna(subset=["ret_net"])
    paper_lines = []
    for mk in models:
        d = done[done["model"] == mk]
        if len(d):
            by_day = d.groupby("signal_date")["ret_net"].mean()
            paper_lines.append(f"{MODELS[mk]}: {len(by_day)} completed days, average {pct(by_day.mean(), 2)} per day, "
                               f"{pct0((by_day > 0).mean())} winning days, $100 → ${100 * (1 + by_day).prod():,.2f}.")
    paper_txt = "<br>".join(html.escape(x) for x in paper_lines) or \
        "No completed paper trades yet - run the script again after the next trading day closes."
    log_rows = "".join(
        f"<tr><td>{pd.Timestamp(r.signal_date).date()}</td><td class='l'>{MODELS.get(r.model, r.model)}</td>"
        f"<td>{html.escape(str(r.ticker))}</td><td>{pct0(r.prob)}</td><td>${r.entry_close:,.2f}</td>"
        f"<td>{'' if pd.isna(r.exit_close) else f'${r.exit_close:,.2f}'}</td><td>{pct(r.ret_net)}</td></tr>"
        for r in log.sort_values(["signal_date", "model"], ascending=[False, True]).head(60).itertuples())

    lstm_li = (f"<li><b>LSTM:</b> a recurrent neural network (PyTorch, 32 hidden units) that reads the last "
               f"{SEQ_LEN} trading days of the same features for each stock. It is retrained on the most recent "
               f"{args.lstm_window} trading days at each step, for {args.lstm_epochs} epochs.</li>"
               if "lstm" in models else f"<li><b>LSTM:</b> {html.escape(lstm_note)}</li>")

    last = pd.Timestamp(today["date"].iloc[0]).date()
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ProsperMind paper-trading report - {last}</title><style>{CSS}</style>
<script>{get_plotlyjs()}</script></head>
<body><div class="viz-root">
<h1>ProsperMind paper-trading report</h1>
<p class="sub">Signals from the close of {last} · generated {dt.datetime.now():%Y-%m-%d %H:%M} · {html.escape(data_note)}</p>
<div class="banner"><b>Paper trading only - not financial advice.</b> {verdict}
Results cover {summary['n_days']} out-of-sample days after {args.cost_bps:.0f} bps cost per trade.</div>
{'<p class="note">' + html.escape(lstm_note) + '</p>' if lstm_note else ''}

<div class="tiles">{tiles}</div>

<h2>Today's picks (top {k}) for the next trading day, by model</h2>
<p class="note">Confidence = the model's estimated probability that the stock finishes the next day in the top 10% of the universe.
The base rate is 10%, so 30% means three times more likely than a random stock - but still more likely to miss than hit.</p>
<table><tr><th>Rank</th>{picks_head}</tr>{picks_rows}</table>
{agree_txt}

<h2>Can you trust each model's confidence?</h2>
<p class="note">Every out-of-sample prediction is sorted into 10 equal groups by confidence. A useful model's line rises to the right:
higher confidence should mean more stocks really finished in the top 10%. Points on the dotted line mean the confidence numbers are accurate as stated.</p>
<div class="chart">{plot_html(f2)}</div>

<h2>Stocks down more than 20% in the past 5 days</h2>
<p class="note">{n_drops} stock{'' if n_drops == 1 else 's'} in the universe fell more than 20% over the last 5 trading days.
Sharp drops can rebound, which is why the models often favor them, but they also signal bad news and higher risk.
Dark bars were picked by at least one model.</p>
{drops_html}

<h2>What $100 would have become</h2>
<p class="note">Walk-forward backtest: every quarter both models are retrained on past data only, then trade the next quarter they have never seen.
Model and random picks pay trading costs daily; "Hold all stocks" buys once and holds.</p>
<div class="chart">{plot_html(f1)}</div>

<h2>How often did a day reach your +10% goal?</h2>
<p class="note">Each bar counts days by a model portfolio's net return. Days to the right of the dotted line met the goal.</p>
<div class="chart">{plot_html(f3)}</div>

<h2>Backtest results</h2>
<table><tr><th>Strategy</th><th>Total</th><th>Avg day</th><th>Win rate</th><th>Days ≥ +10%</th><th>Days ≤ −10%</th><th>Worst day</th><th>Max drawdown</th><th>Sharpe</th></tr>
{stat_rows}</table>
<p class="note">Out-of-sample period {pd.Timestamp(summary['start']).date()} to {pd.Timestamp(summary['end']).date()}.
Returns are close-to-close; real fills, slippage and taxes would make results worse.</p>

<h2>What the gradient-boosting model looks at</h2>
<p class="note">The LSTM has no simple equivalent: it learns patterns across the whole 20-day sequence.</p>
<div class="chart">{plot_html(f4)}</div>

<h2>Paper-trading log</h2>
<p>{paper_txt}</p>
<table><tr><th>Signal date</th><th class='l'>Model</th><th>Ticker</th><th>Confidence</th><th>Entry close</th><th>Exit close</th><th>Net return</th></tr>{log_rows}</table>

<h2>Method and limits</h2>
<ul>
<li><b>Data:</b> daily prices and volume for {args._n_universe} stocks plus SPY. No news, earnings or options data - the main drivers of huge one-day moves are invisible to both models.</li>
<li><b>Label:</b> top 10% of next-day returns, not "+20%". One-day +20% moves are too rare (well under 1% of stock-days) to learn from.</li>
<li><b>Gradient boosting:</b> LightGBM trees on {len(FEATURES)} price/volume features from the latest day, retrained every {args.step} trading days.</li>
{lstm_li}
<li><b>Trading rule:</b> for each model, buy its top {k} at the close and sell at the next close, {args.cost_bps:.0f} bps cost each way.</li>
<li><b>Watch out - high confidence often just means "volatile":</b> wild stocks land in the top 10% more often, but also in the bottom 10%. That's why a decent AUC can still lose money.</li>
<li><b>Survivorship bias:</b> the universe is today's stocks, so companies that collapsed in the past are missing - backtests look better than reality.</li>
<li><b>How to judge it:</b> keep paper-trading for at least 20 trading days. If neither model's log beats random picks, the backtest edge was noise.</li>
</ul>
</div></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", help="file with one ticker per line (default: built-in ~100 stocks)")
    ap.add_argument("--years", type=int, default=5, help="years of history to download (default 5)")
    ap.add_argument("--top-k", type=int, default=5, help="stocks to pick per day (default 5)")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="cost per side in basis points (default 5)")
    ap.add_argument("--min-train", type=int, default=504, help="trading days before first test (default 504 = 2y)")
    ap.add_argument("--step", type=int, default=63, help="retrain every N trading days (default 63)")
    ap.add_argument("--no-lstm", action="store_true", help="skip the LSTM model (faster)")
    ap.add_argument("--lstm-epochs", type=int, default=3, help="LSTM training passes per retrain (default 3)")
    ap.add_argument("--lstm-window", type=int, default=750, help="LSTM trains on the last N trading days (default 750)")
    ap.add_argument("--out", default="output", help="output folder (default ./output)")
    ap.add_argument("--demo", action="store_true", help="use synthetic data (no internet needed)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cost = 2 * args.cost_bps / 1e4  # round trip

    models, lstm_note = ["gbm"], ""
    if args.no_lstm:
        lstm_note = "LSTM skipped (--no-lstm)."
    elif not torch_available():
        lstm_note = "LSTM skipped because PyTorch isn't installed. Run: pip install torch"
        print(lstm_note)
    else:
        models.append("lstm")

    if args.demo:
        print("DEMO MODE: synthetic random-walk data (no real signal).")
        px = load_demo()
        args.min_train = min(args.min_train, 400)
    else:
        tickers = DEFAULT_TICKERS
        if args.tickers:
            with open(args.tickers) as f:
                tickers = [t.strip().upper() for t in f if t.strip() and not t.startswith("#")]
        px = load_yahoo(tickers, args.years)

    args._n_universe = px.loc[px.ticker != MARKET, "ticker"].nunique()
    print(f"Loaded {len(px):,} rows, {args._n_universe} stocks, "
          f"{px['date'].min().date()} to {px['date'].max().date()}")

    df, seqs = build_sequences(build_features(px))
    print(f"Feature rows: {len(df):,}. Models: {', '.join(MODELS[m] for m in models)}. "
          f"Running walk-forward backtest" + (" (the LSTM makes this take several minutes)..." if "lstm" in models else "..."))
    pred = walk_forward(df, seqs, args.min_train, args.step, models, args.lstm_epochs, args.lstm_window)
    bt, summary = backtest(pred, args.top_k, cost, models)

    print("Training final models on all history and ranking the latest day...")
    picks, imp, today = todays_picks(df, seqs, args.top_k, models, args.lstm_epochs, args.lstm_window)
    log_path = os.path.join(args.out, "paper_trades_demo.csv" if args.demo else "paper_trades.csv")
    log = update_paper_log(log_path, picks, px, cost)

    pred.to_csv(os.path.join(args.out, "backtest_predictions.csv.gz"), index=False)
    bt.to_csv(os.path.join(args.out, "backtest_daily.csv"))
    pd.concat([p.assign(model=MODELS[mk]) for mk, p in picks.items()]).to_csv(
        os.path.join(args.out, "todays_picks.csv"), index=False)
    out_html = os.path.join(args.out, "report_demo.html" if args.demo else "report.html")
    build_report(out_html, bt, summary, picks, imp, log, args, cost, args.demo, today, models, lstm_note)

    print("\n=== Backtest (out-of-sample) ===")
    for mk in models:
        s = summary[mk]
        print(f"{MODELS[mk]:18s} total {pct(s['total_return']):>8s} | AUC {summary['auc'][mk]:.3f} | "
              f"picks in top 10%: {pct0(summary['precision_at_k'][mk])} | Sharpe {s['sharpe']:.2f}")
    print(f"{'Random picks':18s} total {pct(summary['random']['total_return']):>8s}")
    print(f"{'Hold all stocks':18s} total {pct(summary['all_stocks']['total_return']):>8s} | "
          f"Sharpe {summary['all_stocks']['sharpe']:.2f}")
    last = today["date"].iloc[0].date()
    for mk in models:
        print(f"\n=== {MODELS[mk]} picks from the close of {last} (confidence = P(top 10%)) ===")
        for t, p in zip(picks[mk].ticker, picks[mk].prob):
            print(f"  {t:6s} {p:.1%}")
    print(f"\nReport: {out_html}\nPaper log: {log_path}\n(Paper trading only - not financial advice.)")


if __name__ == "__main__":
    main()
