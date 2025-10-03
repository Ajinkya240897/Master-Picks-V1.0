"""
Master Picks - Top NIFTY200 variant

Same behavior as Master Picks, but limits the universe to the top 200 tickers (by market cap) drawn from the full NIFTY500 list.
UI title remains "Master Picks". Other logic (interval-aware scoring, financial-health checks, caching, FMP enrichment)
remains unchanged from the Master Picks build.
"""

import streamlit as st
import pandas as pd, numpy as np, yfinance as yf, requests, io, math, time, json, os
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Config and cache paths (same as Master Picks)
APP_ROOT = Path(__file__).parent
CACHE_DIR = APP_ROOT / "cache_master_picks"
PRICE_DIR = CACHE_DIR / "prices"
RESULTS_DIR = CACHE_DIR / "results"
FMP_DIR = CACHE_DIR / "fmp"
PRICE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FMP_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Master Picks", layout="centered")
st.markdown("<h1 style='text-align:center; color:#0b4f6c;'>Master Picks</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#374151;'>Top-NIFTY200 interval-aware, fundamentals & financial-health screened Top-10.</p>", unsafe_allow_html=True)
st.markdown("---")

col1, col2 = st.columns([3,1])
with col1:
    fmp_key_input = st.text_input("FMP API Key (optional)", type="password", help="Optional: improves fundamentals, ratios, earnings & news data.")
with col2:
    interval_label = st.selectbox("Holding interval", ['Shortest (15 days)','Short (1 month)','Mid (3 months)','Long (6 months)','Longest (1 year)'], index=1)
generate = st.button("Generate List")

analyzer = SentimentIntensityAnalyzer()

# Parameters (tunable, same defaults)
HISTORY_DAYS = 365 * 3
PRICE_TTL_HOURS = 24
RESULTS_TTL_HOURS = 12
BATCH_SIZE = 50
MAX_META_WORKERS = 20
TOP_K = 10
MIN_MARKETCAP_EXPERIENCED = 5e9   # 5 billion INR
MIN_MARKETCAP_CORE = 2e10        # 20 billion INR for mid/long emphasis
MIN_AVG_VOLUME = 20000
MIN_AVG_VOLUME_CORE = 50000

# Helpers (same as Master Picks)
def cache_key(fmp_key, interval):
    return (fmp_key.strip()[:24] if fmp_key else "nofmp") + "__" + interval.replace(" ", "_")

def results_path(key):
    return RESULTS_DIR / f"results_{key}.json"

def save_results(key, data):
    results_path(key).write_text(json.dumps({'ts': datetime.now().isoformat(), 'data': data}), encoding='utf-8')

def load_results(key):
    p = results_path(key)
    if not p.exists(): return None
    try:
        j = json.loads(p.read_text(encoding='utf-8'))
        ts = datetime.fromisoformat(j.get('ts'))
        if (datetime.now() - ts) < timedelta(hours=RESULTS_TTL_HOURS):
            return j.get('data')
        return None
    except Exception:
        return None

def price_file(tk): return PRICE_DIR / f"{tk.replace('/','_')}.parquet"
def price_fresh(tk, hours=PRICE_TTL_HOURS):
    p = price_file(tk); 
    if not p.exists(): return False
    try: return (datetime.now() - datetime.fromtimestamp(p.stat().st_mtime)) < timedelta(hours=hours)
    except Exception: return False

def save_price(tk, df):
    try: df.to_parquet(price_file(tk))
    except Exception:
        try: df.to_csv(price_file(tk).with_suffix('.csv'))
        except Exception: pass

def load_price(tk):
    p = price_file(tk)
    if not p.exists(): return None
    try: return pd.read_parquet(p)
    except Exception:
        try: return pd.read_csv(p.with_suffix('.csv'))
        except Exception: return None

# Fetch NIFTY500 list (same)
def fetch_nifty500_list():
    urls = ["https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
            "https://archives.nseindia.com/content/equities/EQUITY_L.csv"]
    headers = {'User-Agent':'Mozilla/5.0'}
    syms = set()
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code==200 and r.text:
                try:
                    df = pd.read_csv(io.StringIO(r.text))
                    for col in ['Symbol','SYMBOL','symbol','Company Name']:
                        if col in df.columns:
                            for s in df[col].dropna().astype(str):
                                syms.add(s.strip().upper())
                            break
                except Exception:
                    for line in r.text.splitlines()[1:]:
                        parts=line.split(",")
                        if parts and parts[0].strip():
                            syms.add(parts[0].strip().upper())
        except Exception:
            continue
    return sorted([s for s in syms if s.isalnum() and 2<=len(s)<=12])

# batch download prices (same)
def batch_download_prices(tickers, period_days=HISTORY_DAYS):
    end = datetime.now(); start = end - timedelta(days=period_days)
    for i in range(0, len(tickers), BATCH_SIZE):
        chunk = tickers[i:i+BATCH_SIZE]
        try:
            df_all = yf.download(chunk, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), group_by='ticker', progress=False)
        except Exception:
            df_all = pd.DataFrame()
        if len(chunk)==1:
            tk = chunk[0]
            if not df_all.empty:
                try:
                    sub = df_all[['Open','High','Low','Close','Volume']].dropna()
                    if not sub.empty: save_price(tk, sub)
                except Exception:
                    pass
        else:
            for tk in chunk:
                try:
                    sub = df_all[tk][['Open','High','Low','Close','Volume']].dropna()
                    if not sub.empty: save_price(tk, sub)
                except Exception:
                    try:
                        single = yf.download(tk, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"), progress=False)
                        if not single.empty:
                            sub = single[['Open','High','Low','Close','Volume']].dropna()
                            if not sub.empty: save_price(tk, sub)
                    except Exception:
                        pass

# meta fetch in parallel (same)
def fetch_meta_parallel(tickers):
    out = {}
    def worker(tk):
        try:
            info = yf.Ticker(tk).info
            mc = info.get('marketCap') or 0
            sector = info.get('sector') or info.get('industry') or "sector N/A"
            pe = info.get('trailingPE') or info.get('forwardPE') or None
            beta = info.get('beta') or None
            return tk, {'marketCap': mc, 'sector': sector, 'pe': pe, 'beta': beta}
        except Exception:
            return tk, {'marketCap':0,'sector':"sector N/A",'pe':None,'beta':None}
    with ThreadPoolExecutor(max_workers=min(MAX_META_WORKERS, len(tickers))) as ex:
        futures = {ex.submit(worker, tk): tk for tk in tickers}
        for fut in as_completed(futures):
            try:
                tk, info = fut.result(); out[tk]=info
            except Exception:
                continue
    return out

# FMP helpers (profiles, ratios, earnings, news) - same as Master Picks
def fmp_profile(symbol, api_key):
    p = FMP_DIR / f"profile_{symbol}.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding='utf-8'))
        except Exception: pass
    if not api_key: return {}
    url = f"https://financialmodelingprep.com/api/v3/profile/{symbol}?apikey={api_key}"
    try:
        r = requests.get(url, timeout=8)
        if r.status_code==200:
            data = r.json()
            if isinstance(data, list) and data: data = data[0]
            p.write_text(json.dumps(data), encoding='utf-8')
            return data
    except Exception:
        pass
    return {}

def fmp_ratios(symbol, api_key):
    p = FMP_DIR / f"ratios_{symbol}.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding='utf-8'))
        except Exception: pass
    if not api_key: return {}
    url = f"https://financialmodelingprep.com/api/v3/ratios/{symbol}?limit=5&apikey={api_key}"
    try:
        r = requests.get(url, timeout=8)
        if r.status_code==200:
            data = r.json()
            p.write_text(json.dumps(data), encoding='utf-8')
            return data
    except Exception:
        pass
    return {}

def fmp_earnings(symbol, api_key):
    p = FMP_DIR / f"earnings_{symbol}.json"
    if p.exists():
        try: return json.loads(p.read_text(encoding='utf-8'))
        except Exception: pass
    if not api_key: return {}
    url = f"https://financialmodelingprep.com/api/v3/historical/earnings/{symbol}?limit=12&apikey={api_key}"
    try:
        r = requests.get(url, timeout=8)
        if r.status_code==200:
            data = r.json(); p.write_text(json.dumps(data), encoding='utf-8'); return data
    except Exception:
        pass
    return {}

def fmp_news(tickers, api_key):
    out = {}
    if not api_key: return out
    base = "https://financialmodelingprep.com/api/v3"
    for i in range(0, len(tickers), 20):
        batch = [t.replace('.NS','') for t in tickers[i:i+20]]
        try:
            q = ",".join(batch)
            url = f"{base}/stock_news?tickers={q}&limit=50&apikey={api_key}"
            r = requests.get(url, timeout=10)
            if r.status_code==200:
                data = r.json()
                for item in data:
                    sym = item.get('symbol'); title = item.get('title') or item.get('text') or ""
                    if sym:
                        tk = sym if sym.endswith('.NS') else sym + '.NS'
                        out.setdefault(tk, []).append(title)
        except Exception:
            continue
    res = {}
    for tk, heads in out.items():
        scores = [analyzer.polarity_scores(h).get('compound',0.0) for h in heads]
        contract = any(any(k in h.lower() for k in ['contract','deal','partnership','won','signed','acquire','mou','moa']) for h in heads)
        res[tk] = {'news_sent': float(np.mean(scores)) if scores else 0.0, 'contract': contract}
    return res

# Financial health checks (same)
def financial_health_checks(symbol, api_key):
    out = {'debt_equity': None, 'profit_margin': None, 'roe': None, 'revenue_growth': None, 'healthy': None}
    if not api_key: return out
    ratios = fmp_ratios(symbol, api_key)
    profile = fmp_profile(symbol, api_key)
    try:
        if isinstance(ratios, list) and ratios:
            r = ratios[0]
            out['debt_equity'] = float(r.get('debtEquity') or r.get('debtToEquity') or 0.0)
            out['profit_margin'] = float(r.get('netProfitMargin') or r.get('profitMargin') or 0.0)
            out['roe'] = float(r.get('returnOnEquity') or r.get('roe') or 0.0)
        earnings = fmp_earnings(symbol, api_key)
        if isinstance(earnings, list) and len(earnings) >= 3:
            revs = [float(e.get('revenue') or e.get('totalRevenue') or 0.0) for e in earnings if e.get('revenue')]
            if len(revs) >= 2:
                out['revenue_growth'] = (revs[0] - revs[-1]) / (revs[-1] if revs[-1]!=0 else 1)
        out['healthy'] = (out.get('debt_equity') is not None and out.get('debt_equity') < 3 and out.get('profit_margin') is not None and out.get('profit_margin') > 0 and out.get('roe') is not None and out.get('roe') > 0)
    except Exception:
        pass
    return out

# Scoring function (same as Master Picks)
def score_for_interval(metrics, meta, earnings_signals, news_info, health, interval_label):
    mean_fw = metrics.get('mean_fw',0); win = metrics.get('win_rate',0.5); vol = metrics.get('vol',0); max_dd = metrics.get('max_dd',1); avg_vol = metrics.get('avg_vol',0)
    mc = meta.get('marketCap',0); pe = meta.get('pe', None); beta = meta.get('beta', None)
    eps_surprise = earnings_signals.get('eps_surprise_recent',0.0) if earnings_signals else 0.0
    eps_trend = earnings_signals.get('eps_trend',0.0) if earnings_signals else 0.0
    rev_trend = earnings_signals.get('rev_trend',0.0) if earnings_signals else 0.0
    news = news_info.get('news_sent',0.0) if news_info else 0.0
    contract = news_info.get('contract', False) if news_info else False
    debt_eq = health.get('debt_equity') if health else None; profit_margin = health.get('profit_margin') if health else None; roe = health.get('roe') if health else None; healthy = health.get('healthy') if health else None

    experience = math.log10(mc+1) if mc>0 else 0.0
    score = 0.0

    if interval_label == 'Shortest (15 days)':
        score += mean_fw * 240.0
        score += win * 70.0
        score += (1.0/(1.0+vol)) * 40.0
        score += math.log10(max(avg_vol,1)) * 6.0
        score += experience * 8.0
        score += max(0.0, eps_surprise) * 380.0
        score += news * 20.0
        if contract: score += 6.0
        if pe and pe>0:
            momentum_ok = mean_fw > 0.01
            safety_ok = (mc >= MIN_MARKETCAP_EXPERIENCED) and (avg_vol >= MIN_AVG_VOLUME) and (eps_surprise > 0 or momentum_ok)
            if safety_ok:
                pe_bonus = min(pe/60.0, 2.5) * (1.0 + eps_surprise*5.0 + mean_fw*50.0)
                score += pe_bonus * 8.0

    elif interval_label == 'Short (1 month)':
        score += mean_fw * 160.0
        score += win * 50.0
        score += (1.0/(1.0+vol)) * 42.0
        score += math.log10(max(avg_vol,1)) * 6.0
        score += experience * 10.0
        score += max(0.0, eps_surprise) * 200.0
        score += eps_trend * 60.0
        score += news * 15.0
        if healthy: score += 10.0
        if contract: score += 5.0
        if pe and pe>0:
            score += (1.0/(1.0+(pe/30.0))) * 6.0

    elif interval_label == 'Mid (3 months)':
        score += mean_fw * 120.0
        score += win * 45.0
        score += (1.0/(1.0+vol)) * 55.0
        score += math.log10(max(avg_vol,1)) * 7.0
        score += experience * 12.0
        score += eps_trend * 100.0
        score += rev_trend * 60.0
        score += news * 12.0
        if healthy: score += 20.0
        if pe and pe>0:
            score += (1.0/(1.0+(pe/25.0))) * 8.0

    else:
        score += (1.0/(1.0+vol)) * 80.0
        score += (1.0/(1.0+max_dd)) * 80.0
        score += math.log10(max(mc,1)) * 12.0
        score += math.log10(max(avg_vol,1)) * 8.0
        score += eps_trend * 140.0
        score += rev_trend * 80.0
        score += (1.0/(1.0+(pe or 100)/20.0)) * 30.0
        score += win * 35.0
        score += news * 10.0
        if healthy: score += 30.0
        if beta := meta.get('beta'): score += (1.0/(1.0+abs(beta))) * 8.0
        if contract: score += 4.0

    if mc < MIN_MARKETCAP_EXPERIENCED:
        score *= 0.6
    if avg_vol < MIN_AVG_VOLUME:
        score *= 0.85
    if healthy:
        score *= 1.08
    score += experience * 2.0
    return float(score)

# Explanation builder (same)
def build_explanation(tk, sector, metrics, meta, earnings_signals, health, news_info, interval_label):
    parts = []
    parts.append(f"{tk} ({sector}) — why this matches **{interval_label}**:")
    mc = meta.get('marketCap') or 0
    if mc>0: parts.append(f"Market cap ≈ {int(mc):,}, indicating institutional size and experience.")
    if interval_label == 'Shortest (15 days)':
        parts.append(f"It shows strong short-term forward returns (~{metrics.get('mean_fw',0)*100:.2f}%) and hit-rate {(metrics.get('win_rate',0)*100):.1f}%.")
        if earnings_signals and earnings_signals.get('eps_surprise_recent',0)>0:
            parts.append(f"Recent EPS surprise {(earnings_signals.get('eps_surprise_recent')*100):.1f}% supports immediate positive reaction.")
        parts.append(f"Liquidity ~{int(metrics.get('avg_vol',0))} shares; volatility {(metrics.get('vol',0)*100):.2f}% daily.")
    elif interval_label == 'Short (1 month)':
        parts.append("Balanced pick: short-term momentum plus recent earnings strength and decent financial health.")
        parts.append(f"EPS surprise: {(earnings_signals.get('eps_surprise_recent',0)*100):.1f}%; EPS trend: {earnings_signals.get('eps_trend',0):.3f}.")
    elif interval_label == 'Mid (3 months)':
        parts.append("Mid-term pick prioritizing earnings/revenue trends, lower volatility and solid financial health.")
        parts.append(f"EPS trend: {earnings_signals.get('eps_trend',0):.3f}; Revenue trend: {earnings_signals.get('rev_trend',0):.3f}.")
    else:
        parts.append("Long-term pick: consistent earnings growth, low volatility, strong balance sheet and reasonable valuation.")
        parts.append(f"EPS trend: {earnings_signals.get('eps_trend',0):.3f}; Revenue trend: {earnings_signals.get('rev_trend',0):.3f}.")
    if news_info and news_info.get('contract'): parts.append("Recent contracts/partnerships reported — potential catalysts.")
    if health and health.get('healthy'): parts.append("Financial health checks passed: manageable leverage and positive profitability.")
    parts.append("Suggested conservative stop-loss: ~6% below entry. Always validate with your prediction model and company filings.")
    return " ".join(parts)

# Main flow: RESTRICT to top 200 by marketCap
if generate:
    st.info("Generating 'Master Picks' for Top NIFTY200 — scanning full NIFTY500 then restricting to top 200 by market cap.")
    key = cache_key(fmp_key_input, interval_label)
    cached = load_results(key)
    if cached:
        st.success("Loaded cached results (fast).")
        for i, it in enumerate(cached[:TOP_K], start=1):
            st.markdown(f"**{i}. {it['ticker']}**  \n{it['explanation']}")
            st.markdown("---")
        st.caption("Cached results. Cache refreshes every 12 hours or when price caches are stale.")
        st.stop()

    nifty = fetch_nifty500_list()
    if not nifty:
        st.error("Failed to fetch NIFTY500 list. Try again later.")
        st.stop()
    tickers_all = [s + ".NS" for s in nifty]

    # fetch meta for universe to rank by marketCap
    st.info("Fetching market metadata (parallel) to identify Top 200 by market cap...")
    meta_all = fetch_meta_parallel(tickers_all)
    # sort by marketCap and select top 200
    ranked = sorted(meta_all.items(), key=lambda x: x[1].get('marketCap',0) or 0, reverse=True)
    top200 = [item[0] for item in ranked[:200]]
    st.info(f"Selected Top {len(top200)} tickers by market cap. Proceeding to price refresh & scoring.")

    # determine which tickers need price refresh within top200
    to_refresh = [t for t in top200 if not price_fresh(t, hours=PRICE_TTL_HOURS)]
    st.info(f"Top200 tickers needing price refresh: {len(to_refresh)}")
    if to_refresh:
        with st.spinner(f"Downloading price history for {len(to_refresh)} tickers..."):
            batch_download_prices(to_refresh, period_days=HISTORY_DAYS)

    # load prices and compute metrics only for top200
    all_prices = {tk: load_price(tk) for tk in top200}
    st.info("Fetching FMP fundamentals/earnings/news (if FMP key provided) and computing scores...")
    meta = {tk: meta_all.get(tk, {}) for tk in top200}
    news_map = fmp_news(top200, fmp_key_input.strip()) if fmp_key_input else {}
    earnings_map = {}
    ratios_map = {}
    health_map = {}
    if fmp_key_input:
        for tk in top200:
            sym = tk.replace('.NS','')
            earnings_map[tk] = fmp_earnings(sym, fmp_key_input.strip())
            ratios_map[tk] = fmp_ratios(sym, fmp_key_input.strip())
            health_map[tk] = financial_health_checks(sym, fmp_key_input.strip())
    chosen_days = {'Shortest (15 days)':15,'Short (1 month)':30,'Mid (3 months)':90,'Long (6 months)':180,'Longest (1 year)':365}[interval_label]
    results = []
    progress = st.progress(0); done = 0; total = len(top200)
    for tk in top200:
        done += 1; progress.progress(int(done/total*100))
        df = all_prices.get(tk)
        if df is None or 'Close' not in df.columns or len(df['Close'].dropna()) < 90:
            continue
        close = df['Close'].dropna()
        daily_ret = close.pct_change().dropna()
        vol = float(daily_ret.std())
        roll_max = close.cummax(); drawdown = (roll_max - close)/roll_max; max_dd = float(drawdown.max())
        fwd = close.shift(-chosen_days)/close - 1; fwd = fwd.dropna()
        if fwd.empty: continue
        mean_fw = float(fwd.mean()); win_rate = float((fwd>0).sum()/len(fwd))
        avg_vol = float(df['Volume'].dropna().tail(90).mean()) if 'Volume' in df.columns else 0.0
        m = meta.get(tk, {}); mc = m.get('marketCap') or 0; pe = m.get('pe') or None; beta = m.get('beta') or None; sector = m.get('sector') or "sector N/A"
        earnings_json = earnings_map.get(tk) if earnings_map else None
        earnings_signals = {}
        if earnings_json:
            eps_list=[]; rev_list=[]; surprises=[]
            try:
                for rec in earnings_json:
                    eps = rec.get('eps') or rec.get('reportedEPS') or None
                    est = rec.get('estimatedEPS') or None
                    rev = rec.get('revenue') or None
                    if eps is not None: eps_list.append(float(eps))
                    if rev is not None: rev_list.append(float(rev))
                    if est is not None and eps is not None:
                        try: surprises.append((float(eps)-float(est))/abs(float(est)) if float(est)!=0 else 0.0)
                        except Exception: pass
                if eps_list: earnings_signals['eps_surprise_recent'] = float(surprises[0]) if surprises else 0.0; earnings_signals['eps_trend'] = float(np.polyfit(range(len(eps_list[-6:])), np.array(eps_list[-6:]), 1)[0]) if len(eps_list)>1 else 0.0
                if rev_list: earnings_signals['rev_trend'] = float(np.polyfit(range(len(rev_list[-6:])), np.array(rev_list[-6:]), 1)[0]) if len(rev_list)>1 else 0.0
            except Exception:
                earnings_signals = {}
        news_info = news_map.get(tk) or {}
        health = health_map.get(tk) if health_map else {}
        metrics = {'mean_fw': mean_fw, 'win_rate': win_rate, 'vol': vol, 'max_dd': max_dd, 'avg_vol': avg_vol}
        score = score_for_interval(metrics, {'marketCap': mc, 'pe': pe, 'beta': beta}, earnings_signals, news_info, health, interval_label)
        results.append({'ticker': tk, 'score': score, 'metrics': metrics, 'meta': {'marketCap': mc, 'pe': pe, 'beta': beta, 'sector': sector}, 'earnings': earnings_signals, 'health': health, 'news': news_info, 'sector': sector})
    if not results:
        st.error("No tickers had sufficient data. Try again later or supply FMP API key.")
        st.stop()
    # apply same filtering & final selection as Master Picks
    if interval_label in ['Mid (3 months)','Long (6 months)','Longest (1 year)']:
        results = [r for r in results if r['meta']['marketCap'] >= MIN_MARKETCAP_CORE and r['metrics']['avg_vol'] >= MIN_AVG_VOLUME_CORE]
        if len(results) < TOP_K:
            results = sorted(results, key=lambda x: x['score'], reverse=True)
    results_sorted = sorted(results, key=lambda x: x['score'], reverse=True)[:TOP_K*3]
    final = sorted(results_sorted, key=lambda x: (x['score'], x['metrics']['avg_vol']), reverse=True)[:TOP_K]
    out_display = []
    for i, it in enumerate(final, start=1):
        expl = build_explanation(it['ticker'], it['sector'], it['metrics'], it['meta'], it['earnings'], it['health'], it['news'], interval_label)
        st.markdown(f"**{i}. {it['ticker']}**  \n{expl}")
        st.markdown("---")
        out_display.append({'ticker': it['ticker'], 'explanation': expl, 'score': it['score']})
    save_results(key, out_display)
    st.caption("Top NIFTY200 Master Picks computed and cached for 12 hours.")