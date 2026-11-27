#!/usr/bin/env python3
"""
prospermind.py - a paper-trading experiment: can ML pick tomorrow's top movers?

Pipeline
  1. Data      daily OHLCV from Yahoo Finance (yfinance) for a stock universe + SPY
  2. Features  momentum, volatility, volume spikes, gaps, RSI, distance from highs, market context
  3. Label     1 if a stock's next-day return is in the TOP 10% of the universe that day
  4. Model     LightGBM classifier (falls back to scikit-learn if LightGBM is missing)
  5. Backtest  walk-forward: train on the past only, test the next quarter, roll forward
  6. Picks     train on all history, rank the latest day, pick the top K
  7. Paper log append today's picks to paper_trades.csv; fill in results on later runs
  8. Report    report.html - a dashboard + written summary you can open in a browser

This is an educational tool, not financial advice. Run it daily for a few weeks
WITHOUT real money and see whether the picks beat the baselines.

Usage
  pip install yfinance lightgbm scikit-learn pandas numpy plotly
  python prospermind.py                      # default universe, 5 years of data
  python prospermind.py --tickers my.txt     # one ticker per line
  python prospermind.py --demo               # synthetic random-walk data (no internet; tests the code)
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


def walk_forward(df: pd.DataFrame, min_train_days: int, step_days: int) -> pd.DataFrame:
    hist = df.dropna(subset=["fwd"])
    dates = np.sort(hist["date"].unique())
    if len(dates) <= min_train_days + 20:
        sys.exit(f"Not enough history: {len(dates)} days (need > {min_train_days + 20}).")
    out = []
    starts = range(min_train_days, len(dates), step_days)
    for k, i in enumerate(starts, 1):
        test_dates = dates[i:i + step_days]
        # Train only on rows whose label was known before the test period begins
        # (labels use the next day, so leave a one-day gap).
        train = hist[hist["date"] < dates[i - 1]]
        test = hist[hist["date"].isin(test_dates)].copy()
        m = make_model()
        m.fit(train[FEATURES], train["label"])
        test["prob"] = m.predict_proba(test[FEATURES])[:, 1]
        out.append(test)
        print(f"  fold {k}/{len(starts)}: train to {pd.Timestamp(dates[i - 1]).date()}, "
              f"test {pd.Timestamp(test_dates[0]).date()} - {pd.Timestamp(test_dates[-1]).date()}")
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------- backtest
def backtest(pred: pd.DataFrame, top_k: int, cost: float, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for d, g in pred.groupby("date"):
        picks = g.nlargest(top_k, "prob")
        rand = g.sample(min(top_k, len(g)), random_state=int(rng.integers(1e9)))
        rows.append({
            "date": d,
            "model": picks["fwd"].mean() - cost,
            "random": rand["fwd"].mean() - cost,
            "all_stocks": g["fwd"].mean(),          # buy-and-hold equal weight, no daily trading cost
            "hit_top10": picks["label"].mean(),
        })
    bt = pd.DataFrame(rows).set_index("date").sort_index()

    def stats(r: pd.Series) -> dict:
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

    summary = {k: stats(bt[k]) for k in ["model", "random", "all_stocks"]}
    try:
        from sklearn.metrics import roc_auc_score
        summary["auc"] = roc_auc_score(pred["label"], pred["prob"])
    except Exception:
        summary["auc"] = np.nan
    summary["precision_at_k"] = bt["hit_top10"].mean()
    summary["n_days"] = len(bt)
    summary["start"], summary["end"] = bt.index.min(), bt.index.max()
    return bt, summary


# ----------------------------------------------------------------------------- live picks + paper log
def todays_picks(df: pd.DataFrame, top_k: int) -> tuple[pd.DataFrame, pd.Series]:
    hist = df.dropna(subset=["fwd"])
    m = make_model()
    m.fit(hist[FEATURES], hist["label"])
    last = df["date"].max()
    today = df[df["date"] == last].copy()
    today["prob"] = m.predict_proba(today[FEATURES])[:, 1]
    picks = today.nlargest(top_k, "prob")[["date", "ticker", "close", "prob", "r1", "r5", "vol_ratio"]]
    return picks, feature_importance(m), today


def update_paper_log(path: str, picks: pd.DataFrame, px: pd.DataFrame, cost: float) -> pd.DataFrame:
    cols = ["signal_date", "ticker", "prob", "entry_close", "exit_date", "exit_close", "ret_net"]
    log = pd.read_csv(path, parse_dates=["signal_date", "exit_date"]) if os.path.exists(path) \
        else pd.DataFrame(columns=cols)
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
    # 2) Append today's picks once per signal date.
    sig = picks["date"].iloc[0]
    if not (log["signal_date"] == sig).any():
        new = pd.DataFrame({"signal_date": picks["date"], "ticker": picks["ticker"],
                            "prob": picks["prob"].round(4), "entry_close": picks["close"].round(4),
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
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}
th,td{text-align:right;padding:7px 10px;border-bottom:1px solid var(--border)}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:500}
.chart{border:1px solid var(--border);border-radius:8px;padding:8px;margin:8px 0}
p.note{color:var(--text-secondary);font-size:13px}
ul{padding-left:20px}li{margin:4px 0}
"""


def pct(x, d=1):
    return "—" if pd.isna(x) else f"{x * 100:+.{d}f}%"


def pct0(x, d=1):
    return "—" if pd.isna(x) else f"{x * 100:.{d}f}%"


def plot_html(fig, first: bool) -> str:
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


def build_report(out_html, bt, summary, picks, imp, log, args, cost, demo, today=None):
    import plotly.graph_objects as go
    from plotly.offline import get_plotlyjs

    m, rnd, allst = summary["model"], summary["random"], summary["all_stocks"]
    start_cash = 100.0
    eq = (1 + bt[["model", "random", "all_stocks"]]).cumprod() * start_cash

    # Chart 1: $100 growth, three series, direct-labelled at the line ends.
    f1 = go.Figure()
    series = [("model", "Model's top picks", "#257de0"), ("random", "Random picks", "#f47230"),
              ("all_stocks", "Hold all stocks", "#00b894")]
    for key, name, color in series:
        f1.add_trace(go.Scatter(x=eq.index, y=eq[key], name=name, mode="lines",
                                line=dict(color=color, width=2),
                                hovertemplate="%{y:$,.2f}<extra>" + name + "</extra>"))
        f1.add_annotation(x=eq.index[-1], y=eq[key].iloc[-1], text=f"${eq[key].iloc[-1]:,.0f}",
                          showarrow=False, xanchor="left", xshift=6, font=dict(size=12, color="#191919"))
    base_layout(f1, 380, "Value of $100")
    f1.update_layout(margin=dict(r=60))

    # Chart 2: distribution of the model portfolio's daily net returns, with the 10% goal marked.
    r = bt["model"] * 100
    f2 = go.Figure(go.Histogram(x=r, nbinsx=60, marker=dict(color="#257de0", line=dict(color="#ffffff", width=1)),
                                name="Days", hovertemplate="%{x}%: %{y} days<extra></extra>"))
    f2.add_vline(x=10, line=dict(color="#191919", width=1, dash="dot"))
    f2.add_annotation(x=10, yref="paper", y=1, text="Your +10% goal", showarrow=False,
                      xanchor="left", xshift=4, font=dict(size=12, color="#191919"))
    f2.add_vline(x=0, line=dict(color="rgba(128,128,128,0.6)", width=1))
    base_layout(f2, 300, "Number of days")
    f2.update_layout(hovermode="closest", xaxis_title="Daily net return of the model's picks (%)", bargap=0.04)

    # Chart 3: feature importance (single series, sorted).
    imp_top = imp.head(10)[::-1]
    f3 = go.Figure(go.Bar(x=imp_top.values * 100, y=[FEATURE_LABELS.get(i, i) for i in imp_top.index],
                          orientation="h", marker=dict(color="#257de0"),
                          hovertemplate="%{y}: %{x:.1f}% of splits<extra></extra>"))
    base_layout(f3, 340, "")
    f3.update_layout(hovermode="closest", xaxis_title="Share of model splits (%)", bargap=0.35)

    # Chart 4: stocks down more than 20% over the past 5 trading days, worst at the top.
    drop_threshold = -0.20
    drops = pd.DataFrame()
    if today is not None:
        drops = today[today["r5"] <= drop_threshold].sort_values("r5", ascending=False)
    pick_set = set(picks["ticker"])
    if len(drops):
        f4 = go.Figure()
        for is_pick, name, color in [(False, "Not picked", "#257de0"), (True, "Model pick", "#f47230")]:
            d = drops[drops["ticker"].isin(pick_set) == is_pick]
            if not len(d):
                continue
            f4.add_trace(go.Bar(
                x=d["r5"] * 100, y=d["ticker"], orientation="h", name=name,
                marker=dict(color=color, line=dict(color="#ffffff", width=2)),
                customdata=np.c_[d["r1"] * 100, d["prob"] * 100, d["close"]],
                text=[f"{v * 100:.1f}%" for v in d["r5"]], textposition="outside",
                textfont=dict(color="#191919", size=12), cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>5-day: %{x:.1f}%<br>1-day: %{customdata[0]:.1f}%"
                              "<br>P(top 10%% tomorrow): %{customdata[1]:.1f}%%<br>Close: $%{customdata[2]:,.2f}"
                              "<extra></extra>"))
        base_layout(f4, max(220, 34 * len(drops) + 90), "")
        f4.update_layout(hovermode="closest", barmode="overlay", bargap=0.3,
                         xaxis_title="5-day return (%)", margin=dict(l=70, r=16),
                         yaxis=dict(categoryorder="array", categoryarray=list(drops["ticker"])))
        f4.update_xaxes(range=[min(drops["r5"].min() * 100 * 1.18, -25), 0])
        drop_rows = "".join(
            f"<tr><td>{html.escape(t)}{' (pick)' if t in pick_set else ''}</td><td>${c:,.2f}</td>"
            f"<td>{pct(a)}</td><td>{pct(b)}</td><td>{pct0(p)}</td></tr>"
            for t, c, a, b, p in zip(*(drops.sort_values("r5")[k] for k in ["ticker", "close", "r5", "r1", "prob"])))
        drops_html = (f"<div class=\"chart\">{plot_html(f4, False)}</div>"
                      f"<table><tr><th>Ticker</th><th>Last close</th><th>5-day</th><th>1-day</th>"
                      f"<th>P(top 10%)</th></tr>{drop_rows}</table>")
    else:
        drops_html = "<p>No stock in the universe fell more than 20% over the past 5 trading days.</p>"
    n_drops = len(drops)

    beat = m["total_return"] > rnd["total_return"]
    verdict = ("The model's picks beat random picks in this backtest" if beat
               else "The model's picks did NOT beat random picks in this backtest")
    data_note = ("SYNTHETIC DEMO DATA - random walks with no real signal. These numbers only show the code works."
                 if demo else f"Yahoo Finance daily data, {args.years}y history, "
                              f"{bt.shape[0]} out-of-sample trading days.")

    picks_rows = "".join(
        f"<tr><td>{html.escape(t)}</td><td>${c:,.2f}</td><td>{pct0(p)}</td><td>{pct(a)}</td>"
        f"<td>{pct(b)}</td><td>{v:.1f}×</td></tr>"
        for t, c, p, a, b, v in zip(picks.ticker, picks.close, picks.prob, picks.r1, picks.r5, picks.vol_ratio))

    def stat_row(name, s):
        return (f"<tr><td>{name}</td><td>{pct(s['total_return'])}</td><td>{pct(s['avg_day'], 2)}</td>"
                f"<td>{pct0(s['win_rate'])}</td><td>{pct0(s['days_10pct'], 1)}</td>"
                f"<td>{pct0(s['days_minus10pct'], 1)}</td><td>{pct(s['worst_day'])}</td>"
                f"<td>{pct(s['max_drawdown'])}</td><td>{s['sharpe']:.2f}</td></tr>")

    done = log.dropna(subset=["ret_net"])
    if len(done):
        by_day = done.groupby("signal_date")["ret_net"].mean()
        paper_txt = (f"{len(by_day)} completed paper-trading days, average {pct(by_day.mean(), 2)} per day, "
                     f"{pct0((by_day > 0).mean())} winning days, $100 would now be "
                     f"${100 * (1 + by_day).prod():,.2f}.")
    else:
        paper_txt = "No completed paper trades yet - run the script again after the next trading day closes."
    log_rows = "".join(
        f"<tr><td>{pd.Timestamp(r.signal_date).date()}</td><td>{html.escape(str(r.ticker))}</td>"
        f"<td>{pct0(r.prob)}</td><td>${r.entry_close:,.2f}</td>"
        f"<td>{'' if pd.isna(r.exit_close) else f'${r.exit_close:,.2f}'}</td><td>{pct(r.ret_net)}</td></tr>"
        for r in log.sort_values("signal_date", ascending=False).head(40).itertuples())

    last = pd.Timestamp(picks["date"].iloc[0]).date()
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ProsperMind paper-trading report - {last}</title><style>{CSS}</style>
<script>{get_plotlyjs()}</script></head>
<body><div class="viz-root">
<h1>ProsperMind paper-trading report</h1>
<p class="sub">Signals from the close of {last} · generated {dt.datetime.now():%Y-%m-%d %H:%M} · {html.escape(data_note)}</p>
<div class="banner"><b>Paper trading only - not financial advice.</b> {verdict}:
{pct(m['total_return'])} for the model vs {pct(rnd['total_return'])} for random picks
over {summary['n_days']} out-of-sample days, after {args.cost_bps:.0f} bps cost per trade.
The model's picks hit +10% or more on {pct0(m['days_10pct'])} of days and lost 10% or more on {pct0(m['days_minus10pct'])}.</div>

<div class="tiles">
<div class="tile"><div class="k">Model total return</div><div class="v">{pct(m['total_return'])}</div><div class="n">random picks: {pct(rnd['total_return'])}</div></div>
<div class="tile"><div class="k">Days with ≥ +10% net</div><div class="v">{pct0(m['days_10pct'])}</div><div class="n">days with ≤ −10%: {pct0(m['days_minus10pct'])}</div></div>
<div class="tile"><div class="k">Winning days</div><div class="v">{pct0(m['win_rate'])}</div><div class="n">avg day {pct(m['avg_day'], 2)}</div></div>
<div class="tile"><div class="k">Picks that landed in top 10%</div><div class="v">{pct0(summary['precision_at_k'])}</div><div class="n">random would be 10% · AUC {summary['auc']:.3f}</div></div>
</div>

<h2>Today's picks (top {args.top_k}) for the next trading day</h2>
<p class="note">Probability = the model's estimate that the stock finishes the next day in the top 10% of the universe.
A pick with 20% is twice the 10% base rate - still far more likely to miss than hit.</p>
<table><tr><th>Ticker</th><th>Last close</th><th>P(top 10%)</th><th>1-day</th><th>5-day</th><th>Volume vs avg</th></tr>{picks_rows}</table>

<h2>Stocks down more than 20% in the past 5 days</h2>
<p class="note">{n_drops} stock{'' if n_drops == 1 else 's'} in the universe fell more than 20% over the last 5 trading days.
Sharp drops can rebound, which is why the model often favors them, but they also signal bad news and higher risk.
Orange bars are in today's picks.</p>
{drops_html}

<h2>What $100 would have become</h2>
<p class="note">Walk-forward backtest: every quarter the model is retrained on past data only, then trades the next quarter it has never seen.
Model and random picks pay trading costs daily; "Hold all stocks" buys once and holds.</p>
<div class="chart">{plot_html(f1, True)}</div>

<h2>How often did a day reach your +10% goal?</h2>
<p class="note">Each bar counts days by the model portfolio's net return. Days to the right of the dotted line met the goal.</p>
<div class="chart">{plot_html(f2, False)}</div>

<h2>Backtest results</h2>
<table><tr><th>Strategy</th><th>Total</th><th>Avg day</th><th>Win rate</th><th>Days ≥ +10%</th><th>Days ≤ −10%</th><th>Worst day</th><th>Max drawdown</th><th>Sharpe</th></tr>
{stat_row("Model's top picks", m)}{stat_row("Random picks", rnd)}{stat_row("Hold all stocks", allst)}</table>
<p class="note">Out-of-sample period {pd.Timestamp(summary['start']).date()} to {pd.Timestamp(summary['end']).date()}.
Returns are close-to-close; real fills, slippage and taxes would make results worse.</p>

<h2>What the model looks at</h2>
<div class="chart">{plot_html(f3, False)}</div>

<h2>Paper-trading log</h2>
<p>{html.escape(paper_txt)}</p>
<table><tr><th>Signal date</th><th>Ticker</th><th>P(top 10%)</th><th>Entry close</th><th>Exit close</th><th>Net return</th></tr>{log_rows}</table>

<h2>Method and limits</h2>
<ul>
<li><b>Data:</b> daily prices and volume for {df_universe_size(picks, args)} stocks plus SPY. No news, earnings or options data - the main drivers of huge one-day moves are invisible to this model.</li>
<li><b>Label:</b> top 10% of next-day returns, not "+20%". One-day +20% moves are too rare (well under 1% of stock-days) to learn from.</li>
<li><b>Model:</b> gradient-boosted trees on {len(FEATURES)} price/volume features, retrained every {args.step} trading days.</li>
<li><b>Trading rule:</b> buy the top {args.top_k} at the close, sell at the next close, {args.cost_bps:.0f} bps cost each way.</li>
<li><b>Watch out - high probability often just means "volatile":</b> wild stocks land in the top 10% more often, but also in the bottom 10%. That's why a decent AUC can still lose money.</li>
<li><b>Survivorship bias:</b> the universe is today's stocks, so companies that collapsed in the past are missing - backtests look better than reality.</li>
<li><b>How to judge it:</b> keep paper-trading for at least 20 trading days. If the log doesn't beat random picks, the backtest edge was noise.</li>
</ul>
</div></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page)


def df_universe_size(picks, args):
    return args._n_universe


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", help="file with one ticker per line (default: built-in ~100 stocks)")
    ap.add_argument("--years", type=int, default=5, help="years of history to download (default 5)")
    ap.add_argument("--top-k", type=int, default=5, help="stocks to pick per day (default 5)")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="cost per side in basis points (default 5)")
    ap.add_argument("--min-train", type=int, default=504, help="trading days before first test (default 504 = 2y)")
    ap.add_argument("--step", type=int, default=63, help="retrain every N trading days (default 63)")
    ap.add_argument("--out", default="output", help="output folder (default ./output)")
    ap.add_argument("--demo", action="store_true", help="use synthetic data (no internet needed)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cost = 2 * args.cost_bps / 1e4  # round trip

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

    df = build_features(px)
    print(f"Feature rows: {len(df):,}. Running walk-forward backtest...")
    pred = walk_forward(df, args.min_train, args.step)
    bt, summary = backtest(pred, args.top_k, cost)

    print("Training final model on all history and ranking the latest day...")
    picks, imp, today = todays_picks(df, args.top_k)
    log_path = os.path.join(args.out, "paper_trades_demo.csv" if args.demo else "paper_trades.csv")
    log = update_paper_log(log_path, picks, px, cost)

    pred.to_csv(os.path.join(args.out, "backtest_predictions.csv.gz"), index=False)
    bt.to_csv(os.path.join(args.out, "backtest_daily.csv"))
    picks.to_csv(os.path.join(args.out, "todays_picks.csv"), index=False)
    out_html = os.path.join(args.out, "report_demo.html" if args.demo else "report.html")
    build_report(out_html, bt, summary, picks, imp, log, args, cost, args.demo, today)

    m, rnd = summary["model"], summary["random"]
    print("\n=== Backtest (out-of-sample) ===")
    print(f"Model total {pct(m['total_return'])} | random {pct(rnd['total_return'])} | "
          f"AUC {summary['auc']:.3f} | picks in top 10%: {pct0(summary['precision_at_k'])}")
    print(f"Days with >= +10% net: {pct0(m['days_10pct'])} | days with <= -10%: {pct0(m['days_minus10pct'])}")
    print(f"\n=== Picks from the close of {picks['date'].iloc[0].date()} ===")
    for t, p in zip(picks.ticker, picks.prob):
        print(f"  {t:6s} P(top 10%) = {p:.1%}")
    print(f"\nReport: {out_html}\nPaper log: {log_path}\n(Paper trading only - not financial advice.)")


if __name__ == "__main__":
    main()
