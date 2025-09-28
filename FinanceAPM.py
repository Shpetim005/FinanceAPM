# FinanceAPM.py — CheatSheet Macro + Markets (smartphone-friendly)
# ---------------------------------------------------------------
# Dépendances: streamlit, pandas, numpy, yfinance, requests, reportlab
# ---------------------------------------------------------------

from datetime import datetime
from io import BytesIO
from typing import Dict, Iterable, Optional, Tuple

import os
import streamlit as st
import pandas as pd
import requests
import yfinance as yf

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas

st.set_page_config(page_title="CheatSheet Macro + Markets", layout="centered", page_icon="📈")
st.title("CheatSheet Macro + Markets")
st.caption("Accès rapide aux indicateurs & marchés — optimisé smartphone 📱")

# ============================ UI HELPERS ============================

def kpi_col(title: str, value: str, delta: Optional[str] = None):
    st.markdown(f"**{title}**")
    st.markdown(f"<h2 style='margin:0'>{value}</h2>", unsafe_allow_html=True)
    if delta:
        st.markdown(f"<small>{delta}</small>", unsafe_allow_html=True)

def safe_line_chart(series_or_df: pd.Series | pd.DataFrame):
    if series_or_df is None or len(series_or_df) == 0:
        st.write("Aucune donnée"); return
    try:
        st.line_chart(series_or_df, use_container_width=True)
    except Exception:
        st.write(series_or_df.tail(10))

def fmt_pct(x: Optional[float]) -> str:
    return f"{x:+.2f}%" if isinstance(x, (int, float)) else "N/A"

def latest_and_yoy(series: pd.Series) -> Tuple[Optional[pd.Timestamp], Optional[float], Optional[float]]:
    if series is None or len(series) == 0:
        return None, None, None
    last_date = series.index.max()
    last_val = series.iloc[-1]
    yoy = None
    try:
        prev_year_val = series.loc[last_date - pd.DateOffset(years=1)]
        if pd.notna(prev_year_val) and prev_year_val != 0:
            yoy = (float(last_val) / float(prev_year_val) - 1.0) * 100.0
    except Exception:
        pass
    return last_date, float(last_val), yoy

# --------- FRED helpers pour packs d'indicateurs ----------
def fred_many(ids: dict[str, str], start="2000-01-01") -> dict[str, Optional[pd.Series]]:
    out = {}
    for k, sid in ids.items():
        out[k] = get_fred_series(sid, start=start)
    return out

def latest_val(series: Optional[pd.Series]) -> Optional[float]:
    if series is None or len(series) == 0:
        return None
    try:
        return float(series.dropna().iloc[-1])
    except Exception:
        return None

# --------- Durée (approx) d'un "par bond" ----------
def par_bond_duration(maturity_years: int, yld_pct: float, freq: int = 2) -> Optional[float]:
    """Durée de Macaulay approx pour une obligation à PAR (coupon = rendement)"""
    try:
        y = yld_pct / 100.0
        n = maturity_years * freq
        r = y / freq
        c = r
        if r == 0:
            return maturity_years
        dur_num = 0.0
        price = 0.0
        for t in range(1, n + 1):
            cf = c if t < n else (c + 1.0)
            disc = (1 + r) ** t
            pv = cf / disc
            price += pv
            dur_num += (t / freq) * pv
        return dur_num / price
    except Exception:
        return None

# ============================ FETCHERS ============================

@st.cache_data(ttl=300)
def get_ticker_hist(ticker: str, period="1mo", interval="1d") -> pd.DataFrame:
    """
    Récupère l'historique Yahoo avec retries intelligents si la réponse est vide.
    """
    def _fetch(p, i):
        df = yf.Ticker(ticker).history(period=p, interval=i)
        if isinstance(df.index, pd.DatetimeIndex) and not df.empty:
            df = df.tz_localize(None)
        return df

    try:
        df = _fetch(period, interval)
        if df is not None and not df.empty:
            return df
    except Exception:
        pass

    for p, i in [("3mo", "1d"), ("1mo", "1h"), ("5d", "1h")]:
        try:
            df = _fetch(p, i)
            if df is not None and not df.empty:
                return df
        except Exception:
            continue

    return pd.DataFrame()

# ---- FX robuste : exchangerate.host -> Yahoo Quote API -> yfinance -> ECB

@st.cache_data(ttl=600)
def get_fx_rate_api(base: str = "USD", symbols: Iterable[str] = ("EUR", "CHF")) -> Dict[str, Optional[float]]:
    url = f"https://api.exchangerate.host/latest?base={base}"
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        if not r.headers.get("Content-Type", "").startswith("application/json"):
            return {s: None for s in symbols}
        data = r.json()
        rates = data.get("rates") if isinstance(data, dict) else None
        if not isinstance(rates, dict):
            return {s: None for s in symbols}
        return {s: (float(rates.get(s)) if rates.get(s) is not None else None) for s in symbols}
    except Exception:
        return {s: None for s in symbols}

def _yahoo_quote_price(symbol: str) -> Optional[float]:
    try:
        url = "https://query1.finance.yahoo.com/v7/finance/quote"
        r = requests.get(url, params={"symbols": symbol}, timeout=10)
        r.raise_for_status()
        js = r.json()
        res = js.get("quoteResponse", {}).get("result", [])
        if res and "regularMarketPrice" in res[0]:
            p = res[0]["regularMarketPrice"]
            return float(p) if p is not None else None
    except Exception:
        pass
    return None

def _fx_fallback_ecb_usdchf() -> Optional[float]:
    try:
        r = requests.get("https://api.exchangerate.host/latest?base=EUR&symbols=USD,CHF", timeout=10)
        r.raise_for_status()
        d = r.json()
        rates = d.get("rates", {})
        eur_usd = rates.get("USD"); eur_chf = rates.get("CHF")
        if eur_usd and eur_chf:
            return float(eur_chf) / float(eur_usd)
    except Exception:
        pass
    return None

@st.cache_data(ttl=600)
def get_fx_rate_with_fallback(base="USD", symbols=("EUR", "CHF")) -> Dict[str, Optional[float]]:
    rates = get_fx_rate_api(base, symbols)

    # Yahoo Quote API direct + réciproques
    def fill_from_yahoo(target: str, direct: str, inverse: str):
        if target in symbols and rates.get(target) is None:
            p = _yahoo_quote_price(direct)
            if p is None:
                inv = _yahoo_quote_price(inverse)
                p = (1.0 / inv) if inv not in (None, 0) else None
            if p is not None:
                rates[target] = p

    fill_from_yahoo("CHF", "USDCHF=X", "CHFUSD=X")
    fill_from_yahoo("EUR", "USDEUR=X", "EURUSD=X")

    # yfinance (historique récent)
    def _yf_last(tkr: str) -> Optional[float]:
        try:
            h = yf.Ticker(tkr).history(period="5d")
            if not h.empty:
                return float(h["Close"].dropna().iloc[-1])
        except Exception:
            pass
        return None

    for tgt, direct, inverse in [("CHF", "USDCHF=X", "CHFUSD=X"), ("EUR", "USDEUR=X", "EURUSD=X")]:
        if tgt in symbols and rates.get(tgt) is None:
            p = _yf_last(direct)
            if p is None:
                inv = _yf_last(inverse)
                p = (1.0 / inv) if inv not in (None, 0) else None
            if p is not None:
                rates[tgt] = p

    # ECB dernier recours pour USD/CHF
    if "CHF" in symbols and rates.get("CHF") is None:
        chf = _fx_fallback_ecb_usdchf()
        if chf is not None:
            rates["CHF"] = chf

    return rates

@st.cache_data(ttl=3600)
def get_fred_series(series_id: str, start="2000-01-01") -> Optional[pd.Series]:
    # clé via secrets, sinon variable d'environnement
    api_key = (st.secrets.get("FRED_API_KEY") if hasattr(st, "secrets") else None) or os.getenv("FRED_API_KEY")
    if not api_key:
        return None
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json", "observation_start": start}
    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        js = r.json()
        if isinstance(js, dict) and "error_code" in js:  # clé invalide, quota, etc.
            return None
        obs = js.get("observations", [])
        if not obs:
            return None
        df = pd.DataFrame(obs)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        ser = df.dropna(subset=["date"]).set_index("date")["value"].dropna()
        ser.index = ser.index.tz_localize(None)
        return ser
    except Exception:
        return None

# ============================ CONTROLS ============================

with st.form("main_controls"):
    country = st.selectbox("Pays pour macro", ["United States", "Global", "Switzerland", "Euro Area"], index=0)
    tickers = st.multiselect(
        "Watchlist (tickers)",
        ["^GSPC", "SPY", "AAPL", "MSFT", "TSLA", "NVDA", "GS", "EURUSD=X", "USDCHF=X", "^VIX", "XAUUSD=X", "CL=F"],
        default=["^GSPC", "AAPL", "MSFT"],
        help="Ajoute tes actifs clés (indices, actions, FX Yahoo).",
    )
    period = st.selectbox("Horizon graphique", ["5d", "1mo", "3mo", "6mo", "1y"], index=1)
    show_debug = st.checkbox("Afficher panneau debug APIs", value=False)
    submitted = st.form_submit_button("Mettre à jour")

st.divider()

# ============================ KPIs ============================

st.subheader("Quick KPIs")
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    try:
        sp = get_ticker_hist("^GSPC", period="5d", interval="1d")
        if sp is None or sp.empty or "Close" not in sp.columns or len(sp["Close"].dropna()) < 2:
            sp = get_ticker_hist("^GSPC", period="1mo", interval="1d")
        if sp is not None and not sp.empty and "Close" in sp.columns and len(sp["Close"].dropna()) >= 2:
            s = sp["Close"].dropna()
            last = s.iloc[-1]; prev = s.iloc[-2]
            pct = (last / prev - 1) * 100
            kpi_col("S&P 500", f"{last:.0f}", f"{pct:+.2f}% (d-1)")
        else:
            kpi_col("S&P 500", "N/A", "")
    except Exception:
        kpi_col("S&P 500", "N/A", "")

with col2:
    rates = get_fx_rate_with_fallback(base="USD", symbols=("EUR", "CHF"))
    usd_chf = rates.get("CHF")
    kpi_col("USD/CHF", f"{usd_chf:.4f}" if isinstance(usd_chf, (int, float)) else "N/A")

with col3:
    usd_eur = rates.get("EUR")
    kpi_col("USD/EUR", f"{usd_eur:.4f}" if isinstance(usd_eur, (int, float)) else "N/A")

if show_debug:
    with st.expander("Debug FX"):
        st.write("Rates via API:", get_fx_rate_api("USD", ("EUR","CHF")))
        st.write("Rates (final):", rates)
    with st.expander("Debug FRED"):
        src = "st.secrets" if (hasattr(st, "secrets") and st.secrets.get("FRED_API_KEY")) else ("ENV" if os.getenv("FRED_API_KEY") else "Aucune")
        st.write("Clé FRED — source:", src)

st.divider()

# ============================ TABS ============================

tab_macro, tab_watch, tab_cheat, tab_export, tab_fi = st.tabs(
    ["📊 Macro", "📈 Watchlist", "📝 Cheat Sheet", "📤 Export", "🧾 Fixed Income"]
)

# ---- MACRO (US) ----
with tab_macro:
    st.markdown("### Macro — United States (FRED)")
    cpi = get_fred_series("CPIAUCSL")
    unrate = get_fred_series("UNRATE")
    dgs10 = get_fred_series("DGS10")
    pmi = get_fred_series("NAPM")

    st.markdown("**US CPI (Index 1982-84=100)**")
    if cpi is not None and len(cpi) > 0:
        ld, lv, yoy = latest_and_yoy(cpi)
        st.write(f"Dernier: **{lv:.1f}** ({ld.date()}) | YoY: {fmt_pct(yoy)}")
        safe_line_chart(cpi.tail(120))
    else:
        st.info("CPI indisponible (ajoute FRED_API_KEY dans st.secrets).")

    st.markdown("**Unemployment Rate (%)**")
    if unrate is not None and len(unrate) > 0:
        ld, lv, yoy = latest_and_yoy(unrate)
        st.write(f"Dernier: **{lv:.1f}%** ({ld.date()}) | ΔYoY: {fmt_pct(yoy)}")
        safe_line_chart(unrate.tail(120))
    else:
        st.info("UNRATE indisponible.")

    st.markdown("**US 10Y Treasury Yield (DGS10, %)**")
    if dgs10 is not None and len(dgs10) > 0:
        ld, lv, yoy = latest_and_yoy(dgs10)
        st.write(f"Dernier: **{lv:.2f}%** ({ld.date()}) | ΔYoY: {fmt_pct(yoy)}")
        safe_line_chart(dgs10.tail(250))
    else:
        st.info("DGS10 indisponible.")

    st.markdown("**ISM Manufacturing PMI (NAPM)**")
    if pmi is not None and len(pmi) > 0:
        ld, lv, yoy = latest_and_yoy(pmi)
        st.write(f"Dernier: **{lv:.1f}** ({ld.date()}) | ΔYoY: {fmt_pct(yoy)}")
        safe_line_chart(pmi.tail(120))
    else:
        st.info("NAPM indisponible.")

    st.markdown("**Fed Funds (EFFR) & Target Upper (DFEDTARU)**")
    effr = get_fred_series("EFFR", start="2015-01-01")
    tgtu = get_fred_series("DFEDTARU", start="2015-01-01")
    safe_line_chart(pd.concat({"EFFR": effr, "TargetU": tgtu}, axis=1).dropna())

    st.markdown("**Retail Sales (RSAFS)**")
    rs = get_fred_series("RSAFS", start="2015-01-01")
    if rs is not None and len(rs):
        ld, lv, yoy = latest_and_yoy(rs)
        st.write(f"Dernier: **{lv:.1f}** ({ld.date()}) | YoY: {fmt_pct(yoy)}")
        safe_line_chart(rs.tail(180))

    st.markdown("**Initial Jobless Claims (ICSA)**")
    claims = get_fred_series("ICSA", start="2015-01-01")
    safe_line_chart(claims)

    st.markdown("**Financial Conditions (NFCI, ANFCI)**")
    nfci  = get_fred_series("NFCI", start="2010-01-01")
    anfci = get_fred_series("ANFCI", start="2010-01-01")
    safe_line_chart(pd.concat({"NFCI": nfci, "ANFCI": anfci}, axis=1).dropna())

# ---- WATCHLIST ----
with tab_watch:
    st.markdown("### Watchlist")
    for t in tickers:
        st.markdown(f"**{t}**")
        try:
            df = get_ticker_hist(t, period=period, interval="1d")
            if df is None or df.empty or "Close" not in df.columns:
                st.write("Données indisponibles."); continue
            last = df["Close"].dropna().iloc[-1]
            first = df["Close"].dropna().iloc[0]
            pct = (last / first - 1) * 100 if first else None
            safe_line_chart(df["Close"])
            st.write(f"Close: **{last:.2f}**" + (f" | Var: {pct:+.2f}%" if pct is not None else ""))
        except Exception:
            st.write("Erreur de récupération des données.")

# ---- CHEAT SHEET ----
with tab_cheat:
    st.markdown("### Bullets prêt-à-dire (auto)")
    bullets = []

    spx_last = None
    try:
        sp = get_ticker_hist("^GSPC", period="5d", interval="1d")
        if sp is not None and not sp.empty:
            spx_last = float(sp["Close"].dropna().iloc[-1])
    except Exception:
        pass

    rates_now = get_fx_rate_with_fallback(base="USD", symbols=("EUR", "CHF"))
    usd_chf = rates_now.get("CHF"); usd_eur = rates_now.get("EUR")

    if isinstance(spx_last, (int, float)):
        bullets.append(f"S&P 500 à ~{spx_last:.0f} pts; momentum court terme affiché en haut.")
    if isinstance(usd_chf, (int, float)):
        bullets.append(f"USD/CHF autour de {usd_chf:.4f}.")
    if isinstance(usd_eur, (int, float)):
        bullets.append(f"USD/EUR autour de {usd_eur:.4f}.")

    for sid, label, fmt, suffix in [
        ("CPIAUCSL", "US CPI", "{:.1f}", ""),
        ("UNRATE", "Chômage US", "{:.1f}", "%"),
        ("DGS10", "US 10Y", "{:.2f}", "%"),
        ("NAPM", "ISM Manufacturing PMI", "{:.1f}", ""),
    ]:
        ser = get_fred_series(sid)
        if ser is not None and len(ser) > 0:
            ld, lv, yoy = latest_and_yoy(ser)
            bullets.append(f"{label} {ld.date()}: {fmt.format(lv)}{suffix} (YoY {fmt_pct(yoy)}).")

    if not bullets:
        st.info("Les données ne sont pas encore chargées (ajoute FRED_API_KEY pour la macro).")
    else:
        for b in bullets:
            st.markdown(f"- {b}")

# ---- EXPORT ----
with tab_export:
    st.markdown("### Export")
    st.caption("Télécharge un instantané JSON et/ou un PDF 1-page récapitulatif.")

    if st.button("Préparer snapshot JSON"):
        snapshot = {
            "generated_at_utc": datetime.utcnow().isoformat() + "Z",
            "country": country,
            "period": period,
            "kpis": {},
            "watchlist": {},
            "fx": {},
            "macro_US": {},
        }
        try:
            sp = get_ticker_hist("^GSPC", period="5d", interval="1d")
            if sp is not None and not sp.empty and "Close" in sp.columns:
                snapshot["kpis"]["spx_last"] = float(sp["Close"].dropna().iloc[-1])
        except Exception:
            pass

        try:
            snapshot["fx"] = get_fx_rate_with_fallback(base="USD", symbols=("EUR", "CHF"))
        except Exception:
            snapshot["fx"] = {}

        def fill_macro(name, ser):
            if ser is None or len(ser) == 0:
                return
            ld, lv, yoy = latest_and_yoy(ser)
            snapshot["macro_US"][name] = {
                "latest_date": str(ld.date()) if ld is not None else None,
                "latest_value": lv,
                "yoy_pct": yoy,
            }

        fill_macro("CPIAUCSL", get_fred_series("CPIAUCSL"))
        fill_macro("UNRATE", get_fred_series("UNRATE"))
        fill_macro("DGS10", get_fred_series("DGS10"))
        fill_macro("NAPM", get_fred_series("NAPM"))

        json_bytes = pd.Series(snapshot, dtype="object").to_json(force_ascii=False, indent=2).encode("utf-8")
        st.download_button("Télécharger snapshot.json", data=json_bytes, file_name="snapshot.json", mime="application/json")

    st.markdown("---")
    st.markdown("#### Export PDF (One-Pager)")
    title = st.text_input("Titre du PDF", value="Cheat Sheet — Macro & Markets")
    add_logo = st.checkbox("Réserver un espace pour un logo (coin haut droit)", value=True)

    if st.button("Générer PDF"):
        buffer = BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        W, H = A4
        left = 2.0 * cm
        top = H - 2.0 * cm
        line_h = 0.6 * cm

        c.setFont("Helvetica-Bold", 14)
        c.drawString(left, top, title)
        c.setFont("Helvetica", 9)
        c.drawString(left, top - 0.5*cm, f"Généré: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
        if add_logo:
            c.rect(W - 5.0*cm, H - 3.0*cm, 3.0*cm, 1.5*cm, stroke=1, fill=0)
            c.setFont("Helvetica", 7)
            c.drawString(W - 4.8*cm, H - 1.7*cm, "Logo")

        y = top - 1.5*cm

        c.setFont("Helvetica-Bold", 11); c.drawString(left, y, "KPIs"); y -= line_h
        try:
            sp = get_ticker_hist("^GSPC", period="5d", interval="1d")
            if sp is not None and not sp.empty:
                s = sp["Close"].dropna()
                if len(s) >= 2:
                    last = float(s.iloc[-1]); prev = float(s.iloc[-2])
                    pct = ((last/prev - 1)*100)
                    c.setFont("Helvetica", 10)
                    c.drawString(left, y, f"S&P 500: {last:,.0f}" + (f" ({pct:+.2f}% d-1)" if prev else ""))
                    y -= line_h
        except Exception:
            pass

        fx = get_fx_rate_with_fallback(base="USD", symbols=("EUR", "CHF"))
        usd_chf, usd_eur = fx.get("CHF"), fx.get("EUR")
        c.setFont("Helvetica", 10)
        c.drawString(left, y, f"USD/CHF: {usd_chf:.4f}" if isinstance(usd_chf,(int,float)) else "USD/CHF: N/A"); y -= line_h
        c.drawString(left, y, f"USD/EUR: {usd_eur:.4f}" if isinstance(usd_eur,(int,float)) else "USD/EUR: N/A"); y -= line_h

        y -= 0.3*cm
        c.setFont("Helvetica-Bold", 11); c.drawString(left, y, "Macro — United States"); y -= line_h

        def draw_macro_line(c, label, ser: Optional[pd.Series], y, fmt="{:.2f}", suffix=""):
            c.setFont("Helvetica", 10)
            if ser is not None and len(ser) > 0:
                ld, lv, yoy = latest_and_yoy(ser)
                lv_str = fmt.format(lv) if lv is not None else "N/A"
                yoy_str = fmt_pct(yoy)
                date_str = str(ld.date()) if ld is not None else "?"
                c.drawString(left, y, f"{label}: {lv_str}{suffix} ({date_str}) | YoY: {yoy_str}")
            else:
                c.drawString(left, y, f"{label}: N/A")
            return y - line_h

        y = draw_macro_line(c, "CPI (CPIAUCSL)", get_fred_series("CPIAUCSL"), y, fmt="{:.1f}")
        y = draw_macro_line(c, "Chômage (UNRATE)", get_fred_series("UNRATE"), y, fmt="{:.1f}", suffix="%")
        y = draw_macro_line(c, "10Y (DGS10)", get_fred_series("DGS10"), y, fmt="{:.2f}", suffix="%")
        y = draw_macro_line(c, "PMI ISM (NAPM)", get_fred_series("NAPM"), y, fmt="{:.1f}")

        y -= 0.3*cm
        c.setFont("Helvetica-Bold", 11); c.drawString(left, y, "Watchlist — Derniers cours"); y -= line_h
        c.setFont("Helvetica", 10)
        for t in tickers:
            try:
                df = get_ticker_hist(t, period="5d", interval="1d")
                if df is not None and not df.empty and "Close" in df.columns:
                    last = float(df["Close"].dropna().iloc[-1])
                    c.drawString(left, y, f"{t}: {last:,.2f}")
                    y -= line_h
                    if y < 2.5*cm:
                        c.showPage(); y = H - 2.5*cm; c.setFont("Helvetica", 10)
                else:
                    c.drawString(left, y, f"{t}: N/A"); y -= line_h
            except Exception:
                c.drawString(left, y, f"{t}: N/A"); y -= line_h

        c.showPage(); c.save()
        pdf_bytes = buffer.getvalue(); buffer.close()
        st.download_button("Télécharger One-Pager.pdf", data=pdf_bytes, file_name="CheatSheet_OnePager.pdf", mime="application/pdf")

# ---- FIXED INCOME ----
with tab_fi:
    st.markdown("### Fixed Income — US")

    fred_ids_curve = {"y1":"DGS1","y2":"DGS2","y5":"DGS5","y7":"DGS7","y10":"DGS10","y20":"DGS20","y30":"DGS30","y3m":"DGS3MO"}
    curve = fred_many(fred_ids_curve, start="2015-01-01")
    y3m = latest_val(curve["y3m"]); y2 = latest_val(curve["y2"]); y10 = latest_val(curve["y10"])

    t10y2y  = get_fred_series("T10Y2Y", start="2015-01-01")
    t10y3m  = get_fred_series("T10Y3M", start="2015-01-01")
    t10y2y_last = latest_val(t10y2y); t10y3m_last = latest_val(t10y3m)

    colA, colB, colC, colD = st.columns(4)
    colA.metric("UST 3M", f"{y3m:.2f}%" if y3m is not None else "N/A")
    colB.metric("UST 2Y", f"{y2:.2f}%" if y2 is not None else "N/A")
    colC.metric("UST 10Y", f"{y10:.2f}%" if y10 is not None else "N/A")
    colD.metric("10Y–2Y", f"{t10y2y_last:+.2f} pp" if t10y2y_last is not None else "N/A")
    st.caption("Pente alternative : 10Y–3M → " + (f"{t10y3m_last:+.2f} pp" if t10y3m_last is not None else "N/A"))

    st.markdown("**Courbe (dernières valeurs)**")
    table_curve = pd.DataFrame({
        "Tenor": ["3M","1Y","2Y","5Y","7Y","10Y","20Y","30Y"],
        "Yield (%)": [y3m, latest_val(curve["y1"]), y2, latest_val(curve["y5"]), latest_val(curve["y7"]), y10, latest_val(curve["y20"]), latest_val(curve["y30"])]
    })
    st.dataframe(table_curve, use_container_width=True)

    st.markdown("---")

    breakeven_5y  = get_fred_series("T5YIE", start="2015-01-01")
    breakeven_10y = get_fred_series("T10YIE", start="2015-01-01")
    infl_5y5y     = get_fred_series("T5YIFR", start="2015-01-01")
    b5  = latest_val(breakeven_5y); b10 = latest_val(breakeven_10y); fwd5y5y = latest_val(infl_5y5y)

    c1, c2, c3 = st.columns(3)
    c1.metric("Breakeven 5Y",  f"{b5:.2f}%" if b5 is not None else "N/A")
    c2.metric("Breakeven 10Y", f"{b10:.2f}%" if b10 is not None else "N/A")
    c3.metric("5Y5Y Inflation", f"{fwd5y5y:.2f}%" if fwd5y5y is not None else "N/A")
    st.caption("Séries FRED: T5YIE, T10YIE, T5YIFR")

    safe_line_chart(pd.concat({"BE5Y": breakeven_5y, "BE10Y": breakeven_10y}, axis=1).dropna().tail(520))

    st.markdown("---")

    ig_oas = get_fred_series("BAMLC0A0CM", start="2010-01-01")   # IG OAS (bps)
    hy_oas = get_fred_series("BAMLH0A0HYM2", start="2010-01-01") # HY OAS (bps)
    ig = latest_val(ig_oas); hy = latest_val(hy_oas)
    d1, d2 = st.columns(2)
    d1.metric("IG OAS", f"{ig:.0f} bps" if ig is not None else "N/A")
    d2.metric("HY OAS", f"{hy:.0f} bps" if hy is not None else "N/A")
    st.caption("FRED: BAMLC0A0CM (IG), BAMLH0A0HYM2 (HY)")
    safe_line_chart(pd.concat({"IG OAS": ig_oas, "HY OAS": hy_oas}, axis=1).dropna().tail(520))

    st.markdown("---")

    mort30 = get_fred_series("MORTGAGE30US", start="2015-01-01")
    m30 = latest_val(mort30)
    ust10_dur = par_bond_duration(10, y10) if y10 is not None else None
    e1, e2 = st.columns(2)
    e1.metric("US Mortgage 30Y", f"{m30:.2f}%" if m30 is not None else "N/A")
    e2.metric("Durée ‘par’ 10Y (approx)", f"{ust10_dur:.2f} ans" if ust10_dur is not None else "N/A")

# Footer
st.caption("Tip: ajoute cette page sur l’écran d’accueil de ton smartphone pour un accès 'app-like'.")
