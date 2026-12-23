"""日本株の短期候補を採点する(個人の検証用)。
朝、東京市場が開く前に実行する。寄り付きで買い、当日の引けで売る想定。

使い方: Windowsでは run.bat をダブルクリックする
"""
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 対象銘柄(自由に増減できる)
STOCKS = {
    "7203.T": "トヨタ自動車", "6758.T": "ソニーグループ", "8035.T": "東京エレクトロン",
    "6857.T": "アドバンテスト", "9984.T": "ソフトバンクグループ", "8306.T": "三菱UFJ",
    "6501.T": "日立製作所", "7974.T": "任天堂", "9983.T": "ファーストリテイリング",
    "4063.T": "信越化学", "8058.T": "三菱商事", "6861.T": "キーエンス",
    "7011.T": "三菱重工", "9432.T": "NTT", "4502.T": "武田薬品",
}
US = {"^GSPC": "sp500", "^IXIC": "nasdaq", "^SOX": "sox", "^VIX": "vix", "JPY=X": "usdjpy"}

COST = 0.002      # 往復の手数料+スリッページの仮定(0.2%)
TOP_N = 3
TEST_DAYS = 250   # 検証する営業日数
RETRAIN = 20      # 何日ごとに学習し直すか
JST = ZoneInfo("Asia/Tokyo")


def fetch(tickers):
    import yfinance as yf
    out = {}
    for t in tickers:
        df = yf.Ticker(t).history(period="5y", auto_adjust=True)
        if df.empty:
            print(f"取得できませんでした: {t}")
            continue
        df.index = pd.to_datetime(df.index.date)
        out[t] = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    return out


def target_date(last_bar, now):
    """次に予測する東京の営業日(土日のみ考慮。祝日は未対応)"""
    today = pd.Timestamp(now.date())
    d = today if today > last_bar and now.hour < 9 else max(today, last_bar) + timedelta(days=1)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def us_features(data):
    frames = []
    for ticker, name in US.items():
        c = data[ticker]["Close"]
        frames.append(pd.DataFrame({f"{name}_1d": c.pct_change(), f"{name}_5d": c.pct_change(5)}))
    return pd.concat(frames, axis=1).sort_index().ffill().dropna()


def stock_features(df, next_day):
    df = df.copy()
    df.loc[next_day] = np.nan  # 予測対象の日(値はまだ無い)
    c, v = df["Close"], df["Volume"]
    diff = c.diff()
    up = diff.clip(lower=0).rolling(14).mean()
    down = (-diff.clip(upper=0)).rolling(14).mean()
    f = pd.DataFrame({
        "ret1": c / c.shift(1) - 1,
        "ret5": c / c.shift(5) - 1,
        "ret20": c / c.shift(20) - 1,
        "ma25_gap": c / c.rolling(25).mean() - 1,
        "rsi": up / (up + down),
        "vol_ratio": v / v.rolling(20).mean().replace(0, np.nan),
    }).shift(1)  # 前日までの情報だけを使う(未来のデータを混ぜない)
    f["target"] = df["Close"] / df["Open"] - 1
    f.index.name = "date"
    return f


def build(data, next_day):
    us = us_features(data)
    us.index.name = "us_date"
    rows = []
    for code in STOCKS:
        if code not in data:
            continue
        df = data[code][data[code].index < next_day]
        f = stock_features(df, next_day).reset_index()
        # 日付の形式(精度)をそろえないと結合に失敗する
        right = us.reset_index()
        f["date"] = f["date"].astype("datetime64[ns]")
        right["us_date"] = right["us_date"].astype("datetime64[ns]")
        # 東京の日付より「前」の米国の終値を結び付ける
        f = pd.merge_asof(f, right, left_on="date", right_on="us_date",
                          allow_exact_matches=False)
        f["code"] = code
        rows.append(f)
    panel = pd.concat(rows, ignore_index=True)
    cols = [c for c in panel.columns if c not in ("date", "us_date", "code", "target")]
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    return panel, cols


def fit(train, cols):
    model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    # 銘柄ごとの感応度の違い(例: 半導体株とSOX)は、この単純なモデルでは区別しない
    model.fit(train[cols], train["target"].clip(-0.1, 0.1))
    return model


def backtest(panel, cols):
    hist = panel.dropna(subset=["target"])
    days = np.sort(hist["date"].unique())[-TEST_DAYS:]
    picks, market = [], []
    for i in range(0, len(days), RETRAIN):
        block = days[i:i + RETRAIN]
        model = fit(hist[hist["date"] < block[0]], cols)
        for d in block:
            day = hist[hist["date"] == d]
            top = day.assign(score=model.predict(day[cols])).nlargest(TOP_N, "score")
            picks.append(top["target"].mean() - COST)
            market.append(day["target"].mean() - COST)
    p, m = np.array(picks), np.array(market)
    return {
        "days": len(p),
        "win_rate": round(float((p > 0).mean()), 3),
        "avg_return": round(float(p.mean()), 5),
        "total_return": round(float(np.prod(1 + p) - 1), 3),
        "benchmark_total": round(float(np.prod(1 + m) - 1), 3),
    }


def run(data, now):
    last_bar = max(data[c].index.max() for c in STOCKS if c in data)
    if last_bar.date() == now.date() and (now.hour, now.minute) < (15, 45):
        last_bar = max(i for c in STOCKS if c in data for i in data[c].index if i.date() < now.date())
    next_day = target_date(last_bar, now)
    panel, cols = build(data, next_day)
    result = backtest(panel, cols)
    model = fit(panel.dropna(subset=["target"]), cols)
    today = panel[panel["date"] == next_day]
    today = today.assign(score=model.predict(today[cols])).nlargest(TOP_N, "score")
    return {
        "date": str(next_day.date()),
        "picks": [{"code": r.code.replace(".T", ""), "name": STOCKS[r.code],
                   "score": round(float(r.score), 5)} for r in today.itertuples()],
        "backtest": result,
    }


def to_html(out, now):
    b = out["backtest"]
    picks = "".join(
        f"<li><b>{p['name']}</b> <small>{p['code']}</small><span>{p['score']:+.2%}</span></li>"
        for p in out["picks"])
    stats = "".join(f"<li>{k}<span>{v}</span></li>" for k, v in [
        ("勝率", f"{b['win_rate']:.1%}"),
        ("1日の平均損益", f"{b['avg_return']:+.2%}"),
        ("累計損益", f"{b['total_return']:+.1%}"),
        ("対象全銘柄を買った場合", f"{b['benchmark_total']:+.1%}"),
    ])
    return f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
<title>株価予測</title>
<style>
:root{{color-scheme:light dark}}
body{{font-family:-apple-system,sans-serif;max-width:32em;margin:auto;padding:16px}}
ul{{list-style:none;padding:0}}
li{{display:flex;gap:8px;padding:12px 0;border-bottom:1px solid #8884}}
span{{margin-left:auto}}
</style>
<h1>{out['date']} の候補</h1><ul>{picks}</ul>
<h2>過去{b['days']}営業日の検証(コスト込み)</h2><ul>{stats}</ul>
<p><small>作成: {now:%m/%d %H:%M}。予測は外れることがあります。投資は自己判断で行ってください。</small></p>
</html>"""


if __name__ == "__main__":
    now = datetime.now(JST)
    out = run(fetch(list(STOCKS) + list(US)), now)
    os.makedirs("public", exist_ok=True)
    with open("public/index.html", "w", encoding="utf-8") as f:
        f.write(to_html(out, now))
    print(json.dumps(out, ensure_ascii=False, indent=2))
