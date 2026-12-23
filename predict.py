"""日本株の短期候補を採点する(個人の検証用)。
東京市場が開く前に実行する。寄り付きで買い、当日の引けで売る想定。
"""
import html
import io
import os
import re
import time
import urllib.request
from datetime import datetime, timedelta
from urllib.parse import urljoin
from zoneinfo import ZoneInfo

import jpholiday
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

US = {"^GSPC": "sp500", "^IXIC": "nasdaq", "^SOX": "sox", "^VIX": "vix", "JPY=X": "usdjpy"}
BETA_TO = ["sp500", "sox", "usdjpy"]   # 銘柄ごとの感応度を測る指標

MIN_TURNOVER = 5e8   # 直近20日の平均売買代金がこれ未満の銘柄は除く(5億円)
COST = 0.002         # 往復の手数料+スリッページの仮定(0.2%)
TOP_N = 3
TEST_DAYS = 250
SWING_DAYS = 5       # 数日取引の保有営業日数
MOVERS_N = 5
SECTORS = {}         # ティッカー -> 33業種
RETRAIN = 20
BATCH = 200
HISTORY = "history.csv"
JST = ZoneInfo("Asia/Tokyo")

JPX_PAGE = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
JPX_FILE = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xlsx"


def http_get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def parse_universe(table):
    """内国株式(プライム・スタンダード・グロース)だけを {ティッカー: 銘柄名} にする"""
    table = table[table["市場・商品区分"].astype(str).str.contains("内国株式")]
    if "33業種区分" in table:
        SECTORS.update({f"{str(c).strip()}.T": str(v) for c, v in zip(table["コード"], table["33業種区分"])})
    return {f"{str(c).strip()}.T": str(n) for c, n in zip(table["コード"], table["銘柄名"])}


def load_universe():
    url = JPX_FILE
    try:
        m = re.search(r'href="([^"]*data_j\.xlsx?)"', http_get(JPX_PAGE).decode("utf-8", "ignore"))
        if m:
            url = urljoin(JPX_PAGE, m.group(1))
    except OSError as e:
        print(f"一覧ページを読めなかったため既定のURLを使います: {e}")
    return parse_universe(pd.read_excel(io.BytesIO(http_get(url))))


def clean(df):
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "Close"])
    df.index = pd.to_datetime(df.index.date)
    return df


def fetch(tickers):
    import yfinance as yf
    out = {}

    def download(names):
        for i in range(0, len(names), BATCH):
            batch = names[i:i + BATCH]
            raw = yf.download(batch, period="3y", auto_adjust=True, group_by="ticker",
                              threads=True, progress=False)
            for t in batch:
                if t in raw.columns.get_level_values(0):
                    df = clean(raw[t])
                    if len(df) > 150:
                        out[t] = df
            print(f"取得中: {min(i + BATCH, len(names))}/{len(names)}", flush=True)
            time.sleep(3)

    download(tickers)
    missing = [t for t in tickers if t not in out]
    if missing:
        time.sleep(60)
        download(missing)
    return out


def fetch_us():
    import yfinance as yf
    out = {}
    for t in US:
        df = yf.Ticker(t).history(period="3y", auto_adjust=True)
        if df.empty:
            raise RuntimeError(f"米国データを取得できませんでした: {t}")
        out[t] = clean(df)
    return out


def is_open(d):
    """東京市場の営業日か(土日・祝日・年末年始を除く)"""
    year_end = (d.month, d.day) in [(12, 31), (1, 1), (1, 2), (1, 3)]
    return d.weekday() < 5 and not year_end and not jpholiday.is_holiday(d.date())


def target_date(now):
    d = pd.Timestamp(now.date())
    if now.hour >= 9:
        d += timedelta(days=1)
    while not is_open(d):
        d += timedelta(days=1)
    return d


def us_features(us):
    frames = []
    for ticker, name in US.items():
        c = us[ticker]["Close"]
        frames.append(pd.DataFrame({f"{name}_1d": c.pct_change(), f"{name}_5d": c.pct_change(5)}))
    f = pd.concat(frames, axis=1).sort_index().ffill().dropna()
    f.index = f.index.astype("datetime64[ns]")
    f.index.name = "us_date"
    return f.reset_index()


def stock_features(df, us, next_day):
    df = df.copy()
    df.index = df.index.astype("datetime64[ns]")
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
        "turnover": (c * v).rolling(20).mean(),
    }).shift(1)  # 前日までの情報だけを使う
    f["target"] = df["Close"] / df["Open"] - 1
    # 寄り付きで買い、SWING_DAYS営業日目の引けで売る場合
    f["target5"] = df["Close"].shift(-(SWING_DAYS - 1)) / df["Open"] - 1
    f.index = f.index.astype("datetime64[ns]")
    f.index.name = "date"
    f = pd.merge_asof(f.reset_index(), us, left_on="date", right_on="us_date",
                      allow_exact_matches=False)
    # 米国の動きに対するこの銘柄の反応の強さ x 前日の米国の動き
    for name in BETA_TO:
        x = f[f"{name}_1d"]
        beta = f["target"].rolling(120, min_periods=80).cov(x) / x.rolling(120, min_periods=80).var()
        f[f"{name}_effect"] = beta.shift(1) * x
    return f


def build(data, us, next_day):
    usf = us_features(us)
    last_bar = next_day
    rows = []
    for code, df in data.items():
        df = df[df.index < last_bar]
        if len(df) < 150:
            continue
        f = stock_features(df, usf, next_day)
        f = f[f["turnover"] >= MIN_TURNOVER].drop(columns=["us_date", "turnover"])
        f["code"] = code
        rows.append(f)
    panel = pd.concat(rows, ignore_index=True)
    cols = [c for c in panel.columns if c not in ("date", "code", "target", "target5")]
    panel = panel.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    panel = panel[panel["target"].isna() | (panel["target"].abs() < 0.35)]  # 異常値を除く
    return panel, cols


def fit(train, cols, target="target"):
    model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    model.fit(train[cols], train[target].clip(-0.2, 0.2))
    return model


def backtest(panel, cols, target="target", hold=1):
    hist = panel.dropna(subset=[target])
    days = np.sort(hist["date"].unique())
    start = len(days) - TEST_DAYS
    picks, market = [], []
    for i in range(start, len(days), RETRAIN):
        block = days[i:i + RETRAIN]
        # 検証期間と結果が重なる日は学習に使わない
        model = fit(hist[hist["date"] < days[i - hold + 1]], cols, target)
        test = hist[hist["date"].isin(block[(np.arange(i, i + len(block)) - start) % hold == 0])]
        if test.empty:
            continue
        test = test.assign(score=model.predict(test[cols]))
        for _, day in test.groupby("date"):
            picks.append(day.nlargest(TOP_N, "score")[target].mean() - COST)
            market.append(day[target].mean() - COST)
    p, m = np.array(picks), np.array(market)
    return {
        "trades": len(p),
        "win_rate": float((p > 0).mean()),
        "avg_return": float(p.mean()),
        "total_return": float(np.prod(1 + p) - 1),
        "benchmark_total": float(np.prod(1 + m) - 1),
    }


def movers(data, names):
    """直近の取引日に大きく動いた銘柄と、データから分かる手がかり"""
    last = pd.Series([df.index[-1] for df in data.values() if len(df)]).mode().max()
    rows = []
    for code, df in data.items():
        if len(df) < 25 or df.index[-1] != last:
            continue
        prev, cur, past = df.iloc[-2], df.iloc[-1], df.iloc[-21:-1]
        if (past["Close"] * past["Volume"]).mean() < MIN_TURNOVER:
            continue
        if abs(cur["Close"] / prev["Close"] - 1) > 0.5:  # データの異常値を除く
            continue
        volume = past["Volume"].mean()
        rows.append({
            "code": code.replace(".T", ""), "name": names[code], "sector": SECTORS.get(code, ""),
            "change": cur["Close"] / prev["Close"] - 1,
            "gap": cur["Open"] / prev["Close"] - 1,
            "vol_ratio": cur["Volume"] / volume if volume else 0,
            "new_high": bool(cur["Close"] > past["Close"].max()),
            "new_low": bool(cur["Close"] < past["Close"].min()),
        })
    t = pd.DataFrame(rows)
    market = t["change"].median()
    sector = t.groupby("sector")["change"].median()

    def clues(r):
        out = []
        sm = sector[r["sector"]]
        if r["sector"] not in ("", "-"):
            if sm * r["change"] > 0 and abs(sm) >= 0.01:
                out.append(f"{r['sector']}の銘柄が全体的に同じ方向({sm:+.1%})")
            else:
                out.append(f"{r['sector']}全体は{sm:+.1%}で、この銘柄特有の材料がある可能性")
        if r["vol_ratio"] >= 2:
            out.append(f"出来高が普段の{r['vol_ratio']:.1f}倍")
        if abs(r["gap"]) >= 0.03:
            out.append(f"寄り付きの時点で{r['gap']:+.1%}(取引時間外の材料の可能性)")
        if r["new_high"]:
            out.append("終値が直近20日の高値を更新")
        if r["new_low"]:
            out.append("終値が直近20日の安値を更新")
        return out

    def top(frame):
        return [{**r, "clues": clues(r)} for r in frame.to_dict("records")]

    return {"date": str(last.date()), "market": float(market),
            "up": top(t[t["change"] > 0].nlargest(MOVERS_N, "change")),
            "down": top(t[t["change"] < 0].nsmallest(MOVERS_N, "change"))}


def update_history(history, data, picks, next_day, now):
    """過去の候補に結果を書き込み、寄り付き前の実行なら今日の候補を追加する"""
    history = history.copy()
    for i, r in history[history["ret"].isna()].iterrows():
        d, df = pd.Timestamp(r["date"]), data.get(f"{r['code']}.T")
        if df is not None and d in df.index:
            history.loc[i, "ret"] = df.loc[d, "Close"] / df.loc[d, "Open"] - 1 - COST
    date = str(next_day.date())
    before_open = next_day.date() == now.date() and now.hour < 9
    if before_open and date not in set(history["date"]):
        new = pd.DataFrame([{"date": date, **p, "ret": np.nan} for p in picks])
        history = new if history.empty else pd.concat([history, new], ignore_index=True)
    return history


def load_history():
    if os.path.exists(HISTORY):
        return pd.read_csv(HISTORY, dtype={"code": str, "date": str})
    return pd.DataFrame(columns=["date", "code", "name", "score", "ret"])


def run(data, us, names, now):
    # 取引中の未確定の値は使わない
    today = pd.Timestamp(now.date())
    if (now.hour, now.minute) < (15, 45):
        data = {c: df[df.index < today] for c, df in data.items()}
    next_day = target_date(now)
    panel, cols = build(data, us, next_day)
    result = backtest(panel, cols)
    cand = panel[panel["date"] == next_day]

    def pick(target):
        model = fit(panel.dropna(subset=[target]), cols, target)
        top = cand.assign(score=model.predict(cand[cols])).nlargest(TOP_N, "score")
        return [{"code": r.code.replace(".T", ""), "name": names[r.code],
                 "score": float(r.score)} for r in top.itertuples()]

    picks = pick("target")
    history = update_history(load_history(), data, picks, next_day, now)
    return {"date": str(next_day.date()), "picks": picks, "backtest": result, "count": len(cand),
            "swing_picks": pick("target5"),
            "swing_backtest": backtest(panel, cols, "target5", SWING_DAYS),
            "movers": movers(data, names),
            "provisional": not (next_day.date() == now.date() and now.hour < 9)}, history


def to_html(out, history, now):
    b = out["backtest"]
    li = lambda left, right: f"<li>{left}<span>{right}</span></li>"
    name = lambda p: f"<b>{html.escape(p['name'])}</b> <small>{p['code']}</small>"
    def links(p):
        base = f"https://finance.yahoo.co.jp/quote/{p['code']}.T"
        return "".join(f'<a href="{base}/{path}" target="_blank" rel="noopener">{label}</a>'
                       for label, path in [("チャート", "chart"), ("ニュース", "news"), ("開示", "disclosure")])
    def cards(items):
        return "".join(
            f'<li class="pick"><div>{name(p)}<span>{p["score"]:+.2%}</span></div><nav>{links(p)}</nav></li>'
            for p in items)

    def mover_cards(items):
        return "".join(
            f'<li class="pick"><div>{name(p)}<span>{p["change"]:+.1%}</span></div>'
            f'<p><small>{"<br>".join(html.escape(c) for c in p["clues"])}</small></p>'
            f'<nav>{links(p)}</nav></li>' for p in items) or li("該当なし", "")

    def stats(x):
        return "".join(li(k, v) for k, v in [
            ("取引回数", f"{x['trades']}回"),
            ("勝率", f"{x['win_rate']:.1%}"),
            ("1回の平均損益", f"{x['avg_return']:+.2%}"),
            ("累計損益", f"{x['total_return']:+.1%}"),
            ("対象銘柄の平均", f"{x['benchmark_total']:+.1%}"),
        ])

    mv = out["movers"]
    note = ("<p><b>仮の候補です。</b>朝9時前の更新後のものを見てください。</p>"
            if out["provisional"] else "")
    done = history.dropna(subset=["ret"])
    if len(done):
        record = (li("判定済み", f"{len(done)}件") + li("勝率", f"{(done['ret'] > 0).mean():.1%}")
                  + li("1件の平均損益", f"{done['ret'].mean():+.2%}"))
    else:
        record = li("まだ結果はありません", "")
    rows = "".join(
        li(f"<small>{r['date'][5:]}</small> {name(r)}",
           "結果待ち" if pd.isna(r["ret"]) else f"{r['ret']:+.2%}")
        for r in history.iloc[::-1].head(30).to_dict("records"))
    return f"""<!doctype html><html lang="ja"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex">
<title>株価予測</title>
<style>
:root{{color-scheme:light dark}}
body{{font-family:-apple-system,sans-serif;max-width:32em;margin:auto;padding:16px}}
ul{{list-style:none;padding:0}}
li{{display:flex;gap:8px;padding:12px 0;border-bottom:1px solid #8884}}
span{{margin-left:auto;white-space:nowrap}}
li.pick{{display:block}}
.pick div{{display:flex;gap:8px}}
nav{{display:flex;gap:8px;margin-top:8px}}
nav a,#tabs button{{flex:1;text-align:center;padding:10px 4px;border:1px solid #8886;border-radius:8px;font:inherit;font-size:14px;text-decoration:none;color:inherit;background:none}}
#tabs{{display:flex;gap:4px;position:sticky;top:0;padding:8px 0;background:Canvas}}
#tabs button[aria-pressed=true]{{background:#0a7aff;border-color:#0a7aff;color:#fff}}
</style>
<div id="tabs"><button data-tab="today">デイトレ</button><button data-tab="swing">数日</button><button data-tab="moves">値動き</button><button data-tab="record">記録</button><button data-tab="test">検証</button></div>
<section id="today"><h1>{out['date']} の候補</h1>{note}<p>寄り付きで買い、当日の引けで売る想定</p><ul>{cards(out['picks'])}</ul>
<p><small>{out['count']}銘柄から選定。数字はモデルの採点で、利益の約束ではありません。</small></p></section>
<section id="swing"><h1>{out['date']} からの候補</h1>{note}<p>寄り付きで買い、{SWING_DAYS}営業日目の引けで売る想定</p><ul>{cards(out['swing_picks'])}</ul></section>
<section id="moves"><h2>{mv['date']} の値動き</h2><p><small>対象銘柄の中央値は{mv['market']:+.1%}。下の説明は値動きのデータから分かる手がかりで、原因を確かめたものではありません。ニュースと開示で確認してください。</small></p>
<h3>上昇</h3><ul>{mover_cards(mv['up'])}</ul><h3>下落</h3><ul>{mover_cards(mv['down'])}</ul></section>
<section id="record"><h2>デイトレの的中記録</h2><ul>{record}</ul><ul>{rows}</ul></section>
<section id="test"><h2>過去の検証(コスト込み)</h2><h3>デイトレ</h3><ul>{stats(out['backtest'])}</ul><h3>数日取引</h3><ul>{stats(out['swing_backtest'])}</ul></section>
<p><small>作成: {now:%m/%d %H:%M}。予測は外れることがあります。投資は自己判断で行ってください。</small></p>
<script>
const buttons = document.querySelectorAll("#tabs button");
function show(id) {{
  buttons.forEach(b => {{
    b.setAttribute("aria-pressed", b.dataset.tab === id);
    document.getElementById(b.dataset.tab).hidden = b.dataset.tab !== id;
  }});
}}
buttons.forEach(b => b.onclick = () => show(b.dataset.tab));
show("today");
</script>
</html>"""


def main():
    now = datetime.now(JST)
    names = load_universe()
    data = fetch(list(names))
    print(f"取得できた銘柄: {len(data)}/{len(names)}")
    if len(data) < 0.8 * len(names):
        raise RuntimeError("取得できた銘柄が少なすぎるため中止します")
    out, history = run(data, fetch_us(), names, now)
    history.to_csv(HISTORY, index=False)
    os.makedirs("public", exist_ok=True)
    with open("public/index.html", "w", encoding="utf-8") as f:
        f.write(to_html(out, history, now))
    print(out)


if __name__ == "__main__":
    main()
