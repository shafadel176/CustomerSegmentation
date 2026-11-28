"""
Customer Segmentation Dashboard - Telco Customer Churn
Created by Shafadel Lestariyan Lainy

Membaca 5 file CSV hasil notebook (satu folder dengan file ini):
    telco_segmented.csv, segment_profile.csv, feature_importance.csv,
    k_eval.csv, model_metrics.csv
Jalankan:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ============================ KONFIGURASI ===================================
BRAND = "Telco Insight"
TITLE = "Customer Segmentation Dashboard"
SUBTITLE = "Segmentasi pelanggan, penyebab churn, dan prioritas program retensi"
AUTHOR = "Shafadel Lestariyan Lainy"
BASE = Path(__file__).parent

# Palet warm tone. Palet kategorikal segmen sudah divalidasi (terpisah jelas
# untuk penglihatan normal maupun buta warna).
BG, CARD, LINE, GRID = "#FAF4EA", "#FFFFFF", "#EADBC8", "#F1E6D6"
INK, MUTED = "#2E1F16", "#7A6656"
ACCENT, ACCENT_SOFT = "#C4501F", "#E8D2B6"
FONT = "Plus Jakarta Sans, Segoe UI, Helvetica, Arial, sans-serif"
RISK_COLORS = {"Rendah": "#F3D9BD", "Sedang": "#E39A55", "Tinggi": "#A3281F"}
D = "&#36;"          # tanda dolar aman untuk markdown (hindari rumus KaTeX)

st.set_page_config(page_title=TITLE, layout="wide", initial_sidebar_state="collapsed")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
html, body, .stApp, [class*="css"] {{ font-family: {FONT}; }}
.stApp {{ background: {BG}; color: {INK}; }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] {{ color: {INK}; }}
#MainMenu, footer {{ visibility: hidden; }}
.stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stToolbar"] {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1280px; }}

.hero {{ background: linear-gradient(120deg, #6E1F15 0%, #A3281F 48%, #D4711A 100%);
  border-radius: 20px; padding: 26px 32px; margin-bottom: 18px; }}
.hero .brand {{ font-size: .8rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #FFE9D2; opacity: .9; }}
.hero h1 {{ font-size: 2.1rem; font-weight: 800; margin: 4px 0 2px; color: #fff !important; padding: 0; }}
.hero h1, .hero h1 span {{ color: #fff !important; }}
.hero .tagline {{ font-size: 1rem; color: #FFE9D2 !important; }}
.hero .by {{ font-size: .86rem; color: #FFE9D2 !important; margin-top: 6px; }}
.hero .chips {{ margin-top: 14px; }}
.hero .chip {{ display: inline-block; background: rgba(255,255,255,.18); border-radius: 999px;
  padding: 4px 12px; font-size: .78rem; font-weight: 600; margin: 0 8px 6px 0; color: #fff !important; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 700; color: {MUTED}; padding: 10px 18px; }}
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p {{ color: #A3281F !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: #A3281F; }}

.kpi {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 1px 2px rgba(90,50,20,.05); height: 100%; }}
.kpi.accent {{ border-left: 5px solid #A3281F; }}
.kpi .l {{ font-size: .74rem; font-weight: 700; color: {MUTED}; letter-spacing: .05em; text-transform: uppercase; }}
.kpi .v {{ font-size: 1.8rem; font-weight: 800; color: {INK}; line-height: 1.15; margin-top: 4px; }}
.kpi .s {{ font-size: .8rem; color: {MUTED}; margin-top: 2px; }}

.insight {{ background: #FFF1DF; border: 1px solid #F2D2A9; border-left: 5px solid #D4711A;
  border-radius: 12px; padding: 14px 18px; color: {INK}; margin: 14px 0 16px; line-height: 1.55; }}
.read {{ background: #FFF8EE; border-left: 4px solid #D4711A; border-radius: 8px; padding: 10px 14px;
  font-size: .87rem; line-height: 1.55; color: {INK}; margin: 10px 0 6px; }}
.note, [data-testid="stMarkdownContainer"] p.note {{ color: {MUTED}; font-size: .86rem; margin-top: 14px; line-height: 1.5; }}
.sec {{ font-weight: 800; font-size: 1.02rem; color: {INK}; margin: 0 0 2px; }}
.sub {{ color: {MUTED}; font-size: .84rem; margin-bottom: 8px; }}
.h2 {{ font-weight: 800; font-size: 1.25rem; color: {INK}; margin: 22px 0 2px; }}

[class*="st-key-card_"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px;
  padding: 16px 18px 10px; box-shadow: 0 1px 2px rgba(90,50,20,.05); }}

.seg {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 16px 18px 14px;
  margin-bottom: 14px; box-shadow: 0 1px 2px rgba(90,50,20,.05); min-height: 345px; }}
.seg .name {{ font-weight: 800; font-size: 1.05rem; }}
.seg .meta {{ color: {MUTED}; font-size: .84rem; margin-top: 2px; }}
.seg .churn {{ font-size: 1.7rem; font-weight: 800; margin: 8px 0 10px; }}
.seg .churn span {{ font-size: .8rem; font-weight: 600; color: {MUTED}; }}
.seg .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
.seg .grid .k {{ font-size: .72rem; color: {MUTED}; font-weight: 600; }}
.seg .grid .x {{ font-size: .98rem; font-weight: 700; }}
.seg .rec {{ background: {BG}; border-radius: 10px; padding: 10px 12px; font-size: .85rem; margin-top: 12px; line-height: 1.5; }}

.result {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 18px 20px; }}
.result .name {{ font-size: 1.35rem; font-weight: 800; }}

.dstable {{ width: 100%; border-collapse: collapse; font-size: .86rem; border: 1px solid {LINE}; margin-top: 4px; }}
.dstable th {{ background: #F3E6D3; color: {MUTED}; text-align: left; padding: 8px 12px; font-weight: 600; }}
.dstable td {{ padding: 8px 12px; border-top: 1px solid {LINE}; vertical-align: top; color: {INK}; line-height: 1.45; }}
.footer {{ background: linear-gradient(135deg, #4A1710 0%, #6E1F15 100%); border-radius: 18px;
  padding: 30px 24px; text-align: center; margin-top: 30px; }}
.footer .t {{ font-family: 'Playfair Display', Georgia, serif; font-size: 1.5rem; font-weight: 700; color: #FFE9D2 !important; }}
.footer .c {{ color: #F2D2B6 !important; font-size: .9rem; margin-top: 8px; }}
</style>
""", unsafe_allow_html=True)


# ============================ UTILITAS ======================================
def fmt_dec(x, d=1):
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_int(x):
    return f"{x:,.0f}".replace(",", ".")


def fmt_pct(x, d=1):
    return f"{fmt_dec(x, d)}%"


def H(html):
    """Render HTML tanpa baris kosong/indentasi (agar tidak dibaca sebagai code block)."""
    s = " ".join(line.strip() for line in html.splitlines() if line.strip())
    key = '<div class="note"'
    if s.startswith(key) and s.endswith("</div>"):
        s = '<p class="note"' + s[len(key):-6] + "</p>"
    st.markdown(s, unsafe_allow_html=True)


def kpi(label, value, sub="", accent=False):
    cls = "kpi accent" if accent else "kpi"
    return (f'<div class="{cls}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def title(text, sub=""):
    H(f'<div class="sec">{text}</div><div class="sub">{sub}</div>')


def read(text):
    """Kotak interpretasi singkat di bawah visualisasi."""
    H(f'<div class="read"><b>Interpretasi:</b> {text}</div>')


def card(key):
    return st.container(key=f"card_{key}")


def show(fig):
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, config=cfg)


def show_df(data, **kw):
    try:
        st.dataframe(data, width="stretch", **kw)
    except Exception:
        st.dataframe(data, use_container_width=True, **kw)


def style(fig, h=300, legend=False):
    fig.update_layout(
        height=h, margin=dict(l=4, r=12, t=8, b=4), showlegend=legend, separators=",.",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK, size=13),
        hoverlabel=dict(bgcolor="#fff", bordercolor=LINE, font=dict(family=FONT, color=INK, size=13)))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=LINE,
                     tickfont=dict(color=MUTED, size=12))
    fig.update_yaxes(showgrid=False, zeroline=False, linecolor=LINE, tickfont=dict(color=INK, size=13))
    try:
        fig.update_traces(marker_cornerradius=4, selector=dict(type="bar"))
    except Exception:
        pass
    return fig


def _mix(t, b=(227, 154, 85), deep=False):
    a = (255, 244, 227)
    t = 0 if np.isnan(t) else min(max(t, 0), 1)
    r, g, bl = (round(a[i] + (b[i] - a[i]) * t) for i in range(3))
    ink = "#FFFFFF" if deep and t > 0.7 else "#2E1F16"
    return f"background-color: rgb({r},{g},{bl}); color: {ink}"


def gradient(sty, cols, deep=False):
    """Gradasi warna krem -> oranye (atau marun bila deep) per kolom, tanpa matplotlib."""
    b = (163, 40, 31) if deep else (227, 154, 85)

    def f(s):
        lo, hi = s.min(), s.max()
        return [_mix((v - lo) / (hi - lo) if hi > lo else 0, b=b, deep=deep) for v in s]
    return sty.apply(f, subset=cols)


def map_style(sty, fn, subset):
    return (sty.map if hasattr(sty, "map") else sty.applymap)(fn, subset=subset)


# ============================ DATA ==========================================
FILES = ["telco_segmented.csv", "segment_profile.csv", "feature_importance.csv",
         "k_eval.csv", "model_metrics.csv"]
missing = [f for f in FILES if not (BASE / f).exists()]
if missing:
    st.error("File berikut belum ada di folder yang sama dengan app.py: " + ", ".join(missing))
    st.stop()

TENURE_LABELS = ["0–12 bln", "13–24 bln", "25–48 bln", "49–72 bln"]
SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
FEAT_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "n_services", "contract_len",
             "is_fiber", "auto_pay", "SeniorCitizen", "has_family"]


@st.cache_data
def load():
    df = pd.read_csv(BASE / "telco_segmented.csv")
    df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72], labels=TENURE_LABELS).astype(str)
    df["Lansia"] = df["SeniorCitizen"].map({1: "Lansia", 0: "Bukan lansia"})
    df["risk_tier"] = df["risk_tier"].astype(str)
    prof = pd.read_csv(BASE / "segment_profile.csv")
    imp = pd.read_csv(BASE / "feature_importance.csv")
    imp = imp.rename(columns={imp.columns[0]: "feature"})
    keval = pd.read_csv(BASE / "k_eval.csv")
    met = pd.read_csv(BASE / "model_metrics.csv")
    return df, prof, imp, keval, dict(zip(met["metric"], met["value"]))


@st.cache_data
def centroids(df):
    """Pusat tiap segmen di ruang fitur terstandar (dasar fitur 'Cari Segmen')."""
    f = pd.DataFrame({
        "tenure": df["tenure"], "MonthlyCharges": df["MonthlyCharges"], "TotalCharges": df["TotalCharges"],
        "n_services": (df[SERVICES] == "Yes").sum(axis=1),
        "contract_len": df["Contract"].map({"Month-to-month": 1, "One year": 12, "Two year": 24}),
        "is_fiber": (df["InternetService"] == "Fiber optic").astype(int),
        "auto_pay": df["PaymentMethod"].str.contains("automatic").astype(int),
        "SeniorCitizen": df["SeniorCitizen"],
        "has_family": ((df["Partner"] == "Yes") | (df["Dependents"] == "Yes")).astype(int)})[FEAT_COLS]
    mu, sd = f.mean(), f.std(ddof=0).replace(0, 1)
    z = (f - mu) / sd
    cen = z.groupby(df["Segment"]).mean()
    return f, mu, sd, cen


df, prof, imp, keval, M = load()

prof = prof.sort_values("churn_rate", ascending=False).reset_index(drop=True)
SEGS = prof["nama_segmen"].tolist()
_base = ["#A3281F", "#D4711A", "#7B4B94", "#9A8419", "#8C7B6B", "#B9A894", "#6B5B4D"]
_cols = (_base[:len(SEGS) - 1] + ["#14A098"]) if len(SEGS) > 1 else [_base[0]]
SEG_COLOR = dict(zip(SEGS, _cols))
P = prof.set_index("nama_segmen")

active = df[df["Churn"] == "No"]
high = active[active["risk_tier"] == "Tinggi"]
total = len(df)
churn_rate = (df["Churn"] == "Yes").mean() * 100
lost_rev = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()

VALMAP = {"Yes": "Ya", "No": "Tidak", "No internet service": "Tanpa internet",
          "No phone service": "Tanpa telepon", "One year": "1 tahun", "Two year": "2 tahun",
          "Month-to-month": "Bulanan", "Fiber optic": "Fiber optic"}
FACTORS = {"Jenis kontrak": "Contract", "Lama berlangganan": "TenureGroup", "Jenis internet": "InternetService",
           "Metode pembayaran": "PaymentMethod", "Dukungan teknis": "TechSupport",
           "Keamanan online": "OnlineSecurity", "Tagihan tanpa kertas": "PaperlessBilling",
           "Punya tanggungan": "Dependents", "Lansia": "Lansia"}
ORDERS = {"Contract": ["Month-to-month", "One year", "Two year"], "TenureGroup": TENURE_LABELS}
BASE_NAMES = {"tenure": "Lama berlangganan", "MonthlyCharges": "Tagihan bulanan", "TotalCharges": "Total tagihan",
              "Contract": "Kontrak", "InternetService": "Internet", "PaymentMethod": "Pembayaran",
              "OnlineSecurity": "Keamanan online", "TechSupport": "Dukungan teknis",
              "OnlineBackup": "Backup online", "DeviceProtection": "Proteksi perangkat",
              "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming film",
              "PaperlessBilling": "Tagihan tanpa kertas", "SeniorCitizen": "Lansia", "MultipleLines": "Jalur ganda",
              "PhoneService": "Layanan telepon", "Partner": "Punya pasangan", "Dependents": "Tanggungan",
              "gender": "Gender"}


def nice(f):
    if "_" in f:
        b, v = f.split("_", 1)
        return f"{BASE_NAMES.get(b, b)}: {VALMAP.get(v, v)}"
    return BASE_NAMES.get(f, f)


def order_of(col, values):
    o = ORDERS.get(col)
    vals = {str(v) for v in values}
    return [v for v in o if v in vals] if o else sorted(vals)


# ============================ HEADER ========================================
H(f"""
<div class="hero">
<div class="brand">{BRAND}</div>
<h1>{TITLE}</h1>
<div class="tagline">{SUBTITLE}</div>
<div class="by">Created by {AUTHOR}</div>
<div class="chips"><span class="chip">{fmt_int(total)} pelanggan</span>
<span class="chip">21 kolom data asli</span>
<span class="chip">{len(SEGS)} segmen (K-Means)</span>
<span class="chip">Sumber: IBM Telco Customer Churn</span></div>
</div>
""")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Ringkasan", "Segmen Pelanggan", "Penyebab Churn", "Pelanggan Berisiko", "Cari Segmen"])

# ============================ TAB 1: RINGKASAN ==============================
with tab1:
    cols = st.columns(5)
    cols[0].markdown(kpi("Total pelanggan", fmt_int(total), "dalam data"), unsafe_allow_html=True)
    cols[1].markdown(kpi("Churn rate", fmt_pct(churn_rate),
                         f"{fmt_int((df['Churn'] == 'Yes').sum())} pelanggan berhenti", True), unsafe_allow_html=True)
    cols[2].markdown(kpi("Tagihan rata-rata", f"{D}{fmt_dec(df['MonthlyCharges'].mean())}", "per pelanggan / bulan"),
                     unsafe_allow_html=True)
    cols[3].markdown(kpi("Pendapatan hilang", f"{D}{fmt_int(lost_rev)}", "per bulan, dari pelanggan churn"),
                     unsafe_allow_html=True)
    cols[4].markdown(kpi("Aktif berisiko tinggi", fmt_int(len(high)),
                         f"tagihan {D}{fmt_int(high['MonthlyCharges'].sum())} / bulan", True), unsafe_allow_html=True)

    top = prof.iloc[0]
    H(f"""<div class="insight"><b>Temuan utama:</b> segmen <b>{top['nama_segmen']}</b> berisi
    {fmt_pct(top['pct_pelanggan'])} pelanggan, tetapi churn-nya mencapai <b>{fmt_pct(top['churn_rate'])}</b>
    ({fmt_dec(top['churn_rate'] / churn_rate)}× rata-rata). Saat ini ada <b>{fmt_int(len(high))} pelanggan aktif
    berisiko tinggi</b> dengan tagihan {D}{fmt_int(high['MonthlyCharges'].sum())} per bulan, itulah prioritas program
    retensi.</div>""")

    c1, c2 = st.columns(2)
    with c1, card("size"):
        title("Ukuran segmen", "Jumlah pelanggan (dan porsinya) di setiap segmen")
        fig = go.Figure(go.Bar(
            y=SEGS, x=P.loc[SEGS, "jumlah"], orientation="h",
            marker_color=[SEG_COLOR[s] for s in SEGS],
            text=[f"{fmt_int(P.loc[s, 'jumlah'])} ({fmt_pct(P.loc[s, 'pct_pelanggan'])})" for s in SEGS],
            textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>%{x:,} pelanggan<extra></extra>"))
        style(fig, 300)
        fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, P["jumlah"].max() * 1.45])
        fig.update_yaxes(autorange="reversed")
        show(fig)
        big = P["jumlah"].sort_values(ascending=False)
        read(f"Segmen terbesar adalah <b>{big.index[0]}</b> ({fmt_pct(P.loc[big.index[0], 'pct_pelanggan'])}); "
             f"dua segmen terbesar menampung {fmt_pct(P.loc[big.index[:2], 'pct_pelanggan'].sum(), 0)} pelanggan. "
             f"Segmen terkecil, <b>{big.index[-1]}</b>, tetap berarti: {fmt_int(big.iloc[-1])} pelanggan.")
    with c2, card("churn"):
        title("Churn rate per segmen", "Garis putus-putus = rata-rata seluruh pelanggan")
        fig = go.Figure(go.Bar(
            y=SEGS, x=P.loc[SEGS, "churn_rate"], orientation="h",
            marker_color=[SEG_COLOR[s] for s in SEGS],
            text=[fmt_pct(P.loc[s, "churn_rate"]) for s in SEGS],
            textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Churn rate %{x:.1f}%<extra></extra>"))
        style(fig, 300)
        fig.update_layout(margin=dict(l=4, r=12, t=26, b=4))
        fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, P["churn_rate"].max() * 1.25])
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(x=churn_rate, line_dash="dash", line_color="#B9A894", line_width=1.5, layer="below",
                      annotation_text=f"Rata-rata {fmt_pct(churn_rate)}", annotation_position="top",
                      annotation_font=dict(color=MUTED, size=12))
        show(fig)
        above = [s for s in SEGS if P.loc[s, "churn_rate"] > churn_rate]
        lo = P["churn_rate"].idxmin()
        read(f"Churn berkisar dari {fmt_pct(P.loc[lo, 'churn_rate'])} (<b>{lo}</b>) sampai "
             f"{fmt_pct(top['churn_rate'])} (<b>{top['nama_segmen']}</b>), selisih "
             f"{fmt_dec(top['churn_rate'] / max(P.loc[lo, 'churn_rate'], .01), 0)}×. "
             f"{len(above)} dari {len(SEGS)} segmen berada di atas rata-rata, maka program retensi cukup "
             "difokuskan pada segmen tersebut.")

    st.markdown("")
    with card("revshare"):
        title("Porsi pelanggan vs porsi pendapatan",
              "Apakah sebuah segmen menyumbang pendapatan lebih besar atau lebih kecil dari jumlah pelanggannya?")
        rev = df.groupby("Segment")["MonthlyCharges"].sum()
        rev_share = (rev / rev.sum() * 100).reindex(SEGS)
        cust_share = P.loc[SEGS, "pct_pelanggan"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=SEGS, y=cust_share, name="Porsi pelanggan", marker_color=ACCENT_SOFT,
                             text=[fmt_pct(v, 0) for v in cust_share], textposition="outside",
                             hovertemplate="<b>%{x}</b><br>Porsi pelanggan %{y:.1f}%<extra></extra>"))
        fig.add_trace(go.Bar(x=SEGS, y=rev_share, name="Porsi pendapatan bulanan", marker_color="#A3281F",
                             text=[fmt_pct(v, 0) for v in rev_share], textposition="outside",
                             hovertemplate="<b>%{x}</b><br>Porsi pendapatan %{y:.1f}%<extra></extra>"))
        style(fig, 330, legend=True)
        fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08,
                          legend=dict(orientation="h", y=1.14, x=0, font=dict(color=INK, size=13)),
                          margin=dict(l=4, r=12, t=40, b=4))
        fig.update_yaxes(showgrid=True, gridcolor=GRID, ticksuffix="%", tickfont=dict(color=MUTED, size=12),
                         range=[0, max(cust_share.max(), rev_share.max()) * 1.2])
        fig.update_xaxes(showgrid=False, tickfont=dict(color=INK, size=12))
        show(fig)
        gap = (rev_share - cust_share)
        g_hi, g_lo = gap.idxmax(), gap.idxmin()
        read(f"<b>{g_hi}</b> menyumbang {fmt_pct(rev_share[g_hi], 0)} pendapatan dari {fmt_pct(cust_share[g_hi], 0)} "
             f"pelanggan (nilai per pelanggan di atas rata-rata). Sebaliknya <b>{g_lo}</b> hanya "
             f"{fmt_pct(rev_share[g_lo], 0)} pendapatan dari {fmt_pct(cust_share[g_lo], 0)} pelanggan. "
             "Bila batang gelap lebih tinggi dari batang terang, segmen itu layak dilindungi lebih dulu.")

    st.markdown("")
    with card("about"):
        title("Tentang dataset", "IBM Telco Customer Churn: data pelanggan perusahaan telekomunikasi (telepon, internet, streaming)")
        a = st.columns(4)
        a[0].markdown(kpi("Baris", fmt_int(total), "1 baris = 1 pelanggan"), unsafe_allow_html=True)
        a[1].markdown(kpi("Kolom asli", "21", "demografi, layanan, akun, target"), unsafe_allow_html=True)
        a[2].markdown(kpi("Target", "Churn", f"Ya {fmt_pct(churn_rate)} · Tidak {fmt_pct(100 - churn_rate)}"),
                      unsafe_allow_html=True)
        a[3].markdown(kpi("Lama langganan", f"0–{int(df['tenure'].max())} bln",
                          f"rata-rata {df['tenure'].mean():.0f} bulan"), unsafe_allow_html=True)
        st.markdown("")
        groups = pd.DataFrame([
            ("Identitas", "customerID", "ID unik tiap pelanggan"),
            ("Demografi", "gender, SeniorCitizen, Partner, Dependents", "Jenis kelamin, lansia, punya pasangan, punya tanggungan"),
            ("Layanan", "PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, "
                        "DeviceProtection, TechSupport, StreamingTV, StreamingMovies",
             "Layanan telepon, jenis internet, dan layanan tambahan"),
            ("Akun dan tagihan", "tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges",
             "Lama berlangganan, jenis kontrak, metode bayar, tagihan bulanan dan total"),
            ("Target", "Churn", "Ya = pelanggan berhenti dalam sebulan terakhir"),
        ], columns=["Kelompok", "Kolom", "Keterangan"])
        rows_ = "".join(f"<tr><td><b>{a_}</b></td><td>{b_}</td><td>{c_}</td></tr>"
                        for a_, b_, c_ in groups.itertuples(index=False))
        H('<table class="dstable"><thead><tr><th>Kelompok</th><th>Kolom</th><th>Keterangan</th></tr></thead>'
          f'<tbody>{rows_}</tbody></table>')
        n_blank = int((df["tenure"] == 0).sum())
        H(f'<div class="note"><b>Pembersihan data:</b> {n_blank} pelanggan baru (lama berlangganan 0 bulan) belum '
          'memiliki total tagihan (kosong di data asli), diisi 0. Segmentasi memakai 9 fitur turunan: lama berlangganan, '
          'tagihan bulanan, total tagihan, jumlah layanan tambahan, lama kontrak, pengguna fiber, bayar otomatis, '
          'lansia, dan punya keluarga.</div>')
        with st.expander("Lihat pratinjau data (50 baris pertama)"):
            prev = df[["customerID", "Segment", "tenure", "Contract", "InternetService", "PaymentMethod",
                       "MonthlyCharges", "TotalCharges", "Churn"]].head(50)
            show_df(prev, hide_index=True, height=280)

# ============================ TAB 2: SEGMEN =================================
with tab2:
    with card("scatter"):
        title("Peta segmen pelanggan",
              "Setiap titik = satu pelanggan. Titik yang berdekatan memiliki profil yang mirip (PCA 2 dimensi).")
        sc1, sc2 = st.columns([1.2, 2])
        mode = sc1.radio("Warnai berdasarkan", ["Segmen", "Tingkat risiko", "Status churn"], horizontal=True,
                         key="sc_mode")
        sc_sel = sc2.multiselect("Tampilkan segmen", SEGS, default=SEGS, key="sc_sel")
        d0 = df[df["Segment"].isin(sc_sel)]
        if mode == "Segmen":
            groups_ = [(s, SEG_COLOR[s], d0["Segment"] == s) for s in SEGS if s in sc_sel]
        elif mode == "Tingkat risiko":
            groups_ = [(t, RISK_COLORS[t], d0["risk_tier"] == t) for t in ["Rendah", "Sedang", "Tinggi"]]
        else:
            groups_ = [("Churn", "#A3281F", d0["Churn"] == "Yes"), ("Bertahan", "#14A098", d0["Churn"] == "No")]
        if d0.empty:
            st.info("Pilih minimal satu segmen.")
        else:
            fig = go.Figure()
            for name, colr, _ in groups_:
                fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, hoverinfo="skip",
                                         marker=dict(size=11, color=colr)))
            for name, colr, mask in groups_[::-1]:
                d = d0[mask]
                fig.add_trace(go.Scattergl(
                    x=d["PC1"], y=d["PC2"], mode="markers", name=name, showlegend=False,
                    marker=dict(size=5, color=colr, opacity=0.55),
                    customdata=d[["Segment", "tenure", "MonthlyCharges"]].values,
                    hovertemplate="<b>%{customdata[0]}</b><br>Lama berlangganan %{customdata[1]} bln"
                                  "<br>Tagihan $%{customdata[2]:.2f}<extra></extra>"))
            style(fig, 420, legend=True)
            fig.update_layout(margin=dict(l=4, r=12, t=40, b=4),
                              legend=dict(orientation="h", y=1.09, x=0, font=dict(color=INK, size=13)))
            fig.update_xaxes(showticklabels=False, title=dict(text="Komponen 1", font=dict(color=MUTED, size=12)))
            fig.update_yaxes(showticklabels=False, title=dict(text="Komponen 2", font=dict(color=MUTED, size=12)),
                             showgrid=True, gridcolor=GRID)
            show(fig)
        k_row = keval[keval["k"] == len(SEGS)]
        sil = float(k_row["silhouette"].iloc[0]) if len(k_row) else float("nan")
        read(f"Titik dengan warna sama cenderung mengelompok, tetapi batas antarsegmen saling tumpang-tindih "
             f"(Silhouette {fmt_dec(sil, 2)}, kategori lemah-sedang): pelanggan di tepi dua segmen punya ciri "
             "campuran. Ganti pewarnaan ke <i>Tingkat risiko</i> atau <i>Status churn</i> untuk melihat apakah "
             "pelanggan berisiko memang menumpuk di area tertentu.")

    st.markdown("")
    mtm = df.groupby("Segment")["Contract"].apply(lambda s: (s == "Month-to-month").mean() * 100)
    cc = st.columns(2)
    for i, s in enumerate(SEGS):
        r = P.loc[s]
        with cc[i % 2]:
            H(f"""
            <div class="seg" style="border-top:5px solid {SEG_COLOR[s]}">
            <div class="name">{s}</div>
            <div class="meta">{fmt_int(r['jumlah'])} pelanggan · {fmt_pct(r['pct_pelanggan'])} dari total</div>
            <div class="churn">{fmt_pct(r['churn_rate'])} <span>churn rate</span></div>
            <div class="grid">
            <div><div class="k">Lama berlangganan</div><div class="x">{r['avg_tenure']:.0f} bln</div></div>
            <div><div class="k">Tagihan / bulan</div><div class="x">{D}{fmt_dec(r['avg_monthly'])}</div></div>
            <div><div class="k">Layanan tambahan</div><div class="x">{fmt_dec(r['avg_services'])}</div></div>
            <div><div class="k">Kontrak bulanan</div><div class="x">{mtm.get(s, 0):.0f}%</div></div>
            <div><div class="k">Pengguna fiber</div><div class="x">{r['pct_fiber']:.0f}%</div></div>
            <div><div class="k">Bayar otomatis</div><div class="x">{r['pct_autopay']:.0f}%</div></div>
            </div>
            <div class="rec"><b>Strategi:</b> {r['rekomendasi']}</div>
            </div>
            """)
    H('<div class="note">Profil dihitung dari seluruh pelanggan. Segmen diurutkan dari churn tertinggi.</div>')

    # ---- tabel profil lengkap
    with card("proftable"):
        title("Tabel profil segmen lengkap",
              "Semakin oranye sebuah sel, semakin tinggi nilainya dibanding segmen lain pada kolom yang sama")
        rev_ = df.groupby("Segment")["MonthlyCharges"].sum()
        full = pd.DataFrame({
            "Segmen": SEGS,
            "Pelanggan": P.loc[SEGS, "jumlah"].values,
            "% Pelanggan": P.loc[SEGS, "pct_pelanggan"].values,
            "Churn rate (%)": P.loc[SEGS, "churn_rate"].values,
            "Lama langganan (bln)": P.loc[SEGS, "avg_tenure"].values,
            "Tagihan/bln ($)": P.loc[SEGS, "avg_monthly"].values,
            "Total tagihan ($)": P.loc[SEGS, "avg_total"].values,
            "Layanan tambahan": P.loc[SEGS, "avg_services"].values,
            "Lama kontrak (bln)": P.loc[SEGS, "avg_contract"].values,
            "% Kontrak bulanan": mtm.reindex(SEGS).values,
            "% Fiber": P.loc[SEGS, "pct_fiber"].values,
            "% Bayar otomatis": P.loc[SEGS, "pct_autopay"].values,
            "% Lansia": P.loc[SEGS, "pct_senior"].values,
            "% Punya keluarga": P.loc[SEGS, "pct_family"].values,
            "Pendapatan/bln ($)": rev_.reindex(SEGS).values,
            "Strategi": P.loc[SEGS, "rekomendasi"].values})
        num = [c for c in full.columns if c not in ("Segmen", "Strategi")]
        fm = {c: (lambda v: fmt_dec(v, 1)) for c in num}
        fm.update({c: fmt_int for c in ("Pelanggan", "Pendapatan/bln ($)", "Total tagihan ($)")})
        try:
            prof_cfg = {"Segmen": st.column_config.TextColumn("Segmen", pinned=True),
                        "Strategi": st.column_config.TextColumn("Strategi", width="large")}
        except TypeError:                       # Streamlit lama tanpa parameter pinned
            prof_cfg = None
        show_df(gradient(full.style, num).format(fm), hide_index=True,
                height=35 * (len(full) + 1) + 3,
                column_config=prof_cfg)
        st.download_button("Unduh tabel profil (CSV)", full.to_csv(index=False).encode("utf-8"),
                           "profil_segmen_lengkap.csv", "text/csv")
        _hi, _lo, _m = SEGS[0], SEGS[-1], mtm.reindex(SEGS)
        read(f"<b>{_hi}</b> churn-nya tertinggi ({fmt_pct(P.loc[_hi, 'churn_rate'])}) dengan {fmt_pct(_m[_hi], 0)} "
             f"kontrak bulanan dan lama langganan rata-rata {P.loc[_hi, 'avg_tenure']:.0f} bulan; <b>{_lo}</b> "
             f"terendah ({fmt_pct(P.loc[_lo, 'churn_rate'])}) dengan hanya {fmt_pct(_m[_lo], 0)} kontrak bulanan dan "
             f"{P.loc[_lo, 'avg_tenure']:.0f} bulan langganan. Baca per kolom untuk membandingkan segmen; "
             "kolom <i>Strategi</i> adalah tindakan yang disarankan.")

    st.markdown("")
    # ---- heatmap indeks
    with card("heat"):
        title("Ciri khas tiap segmen dibanding rata-rata",
              "Indeks 100 = sama dengan rata-rata pelanggan; 150 = 1,5× lebih tinggi; 50 = setengahnya")
        HM = {"avg_tenure": "Lama langganan", "avg_monthly": "Tagihan bulanan", "avg_services": "Layanan tambahan",
              "avg_contract": "Lama kontrak", "pct_fiber": "Fiber", "pct_autopay": "Bayar otomatis",
              "pct_senior": "Lansia", "pct_family": "Punya keluarga", "churn_rate": "Churn"}
        w = P["jumlah"]
        z = pd.DataFrame({HM[c]: P.loc[SEGS, c] / ((P[c] * w).sum() / w.sum()) * 100 for c in HM})
        xl = [c.replace(" ", "<br>") for c in z.columns]
        fig = go.Figure(go.Heatmap(
            z=z.values, x=xl, y=SEGS, zmin=0, zmax=200,
            colorscale=[[0, "#14A098"], [0.5, "#F5EFE6"], [1, "#A3281F"]], showscale=False,
            text=[[f"{v:.0f}" for v in row] for row in z.values], xgap=3, ygap=3,
            hovertemplate="<b>%{y}</b><br>%{x}: indeks %{text}<extra></extra>"))
        for i_, sg in enumerate(SEGS):
            for j_, cn in enumerate(xl):
                v_ = z.iloc[i_, j_]
                fig.add_annotation(x=cn, y=sg, text=f"{v_:.0f}", showarrow=False,
                                   font=dict(size=13, color="#FFFFFF" if v_ >= 170 else INK))
        style(fig, 120 + 58 * len(SEGS))
        fig.update_layout(margin=dict(l=4, r=12, t=8, b=4))
        fig.update_xaxes(side="top", showgrid=False, automargin=True, tickfont=dict(color=INK, size=12))
        fig.update_yaxes(autorange="reversed", showgrid=False)
        show(fig)
        s_top = SEGS[0]
        r_top = z.loc[s_top].drop("Churn").sort_values()
        r_lo = z.loc[SEGS[-1]].drop("Churn").sort_values()
        read(f"<b>{s_top}</b> menonjol pada <b>{r_top.index[-1]}</b> (indeks {r_top.iloc[-1]:.0f}) dan paling "
             f"rendah pada <b>{r_top.index[0]}</b> (indeks {r_top.iloc[0]:.0f}), dengan churn {z.loc[s_top, 'Churn']:.0f}. "
             f"Kebalikannya, <b>{SEGS[-1]}</b> tertinggi pada <b>{r_lo.index[-1]}</b> ({r_lo.iloc[-1]:.0f}) dan "
             f"churn-nya hanya {z.loc[SEGS[-1], 'Churn']:.0f}. Merah = di atas rata-rata, hijau-biru = di bawah.")

    st.markdown("")
    # ---- drill-down
    with card("drill"):
        title("Telusuri satu segmen", "Pilih segmen dan karakteristik; bandingkan komposisinya dengan seluruh pelanggan")
        dd1, dd2 = st.columns([2.2, 1])
        seg_pick = dd1.radio("Segmen", SEGS, horizontal=True, key="dd_seg")
        dim_name = dd2.selectbox("Karakteristik", list(FACTORS), key="dd_dim")
        dim = FACTORS[dim_name]
        ds = df[df["Segment"] == seg_pick]
        cats = order_of(dim, df[dim].astype(str).unique())
        in_seg = ds[dim].astype(str).value_counts(normalize=True).reindex(cats).fillna(0) * 100
        overall = df[dim].astype(str).value_counts(normalize=True).reindex(cats).fillna(0) * 100
        ch_seg = (ds.assign(c=(ds["Churn"] == "Yes")).groupby(ds[dim].astype(str))["c"].mean()
                  .reindex(cats) * 100)
        labels_ = [VALMAP.get(c, c) for c in cats]
        fig = go.Figure()
        fig.add_trace(go.Bar(y=labels_, x=in_seg.values, orientation="h", name=seg_pick,
                             marker_color=SEG_COLOR[seg_pick],
                             text=[fmt_pct(v, 0) for v in in_seg], textposition="outside", cliponaxis=False,
                             customdata=[("-" if pd.isna(v) else fmt_pct(v)) for v in ch_seg],
                             hovertemplate="<b>%{y}</b><br>%{x:.1f}% dari segmen"
                                           "<br>Churn di kelompok ini: %{customdata}<extra></extra>"))
        fig.add_trace(go.Bar(y=labels_, x=overall.values, orientation="h", name="Semua pelanggan",
                             marker_color="#CDBBA5",
                             text=[fmt_pct(v, 0) for v in overall], textposition="outside", cliponaxis=False,
                             hovertemplate="<b>%{y}</b><br>%{x:.1f}% dari semua pelanggan<extra></extra>"))
        style(fig, 110 + 62 * len(cats), legend=True)
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08,
                          legend=dict(orientation="h", y=1.12, x=0, font=dict(color=INK, size=13)),
                          margin=dict(l=4, r=12, t=40, b=4))
        fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, max(in_seg.max(), overall.max()) * 1.25])
        fig.update_yaxes(autorange="reversed")
        show(fig)
        diff = (in_seg - overall)
        cmax = diff.idxmax()
        read(f"Pada <b>{seg_pick}</b>, kelompok <b>{VALMAP.get(cmax, cmax)}</b> paling menonjol: "
             f"{fmt_pct(in_seg[cmax], 0)} anggota segmen vs {fmt_pct(overall[cmax], 0)} di seluruh pelanggan "
             f"(selisih {diff[cmax]:+.0f} poin). Arahkan kursor ke batang segmen untuk melihat churn rate kelompok itu.")

    st.markdown("")
    # ---- pemilihan jumlah segmen
    with card("kchoice"):
        title("Mengapa jumlah segmennya " + str(len(SEGS)) + "?",
              "Dua ukuran berbeda sehingga ditampilkan terpisah (bukan satu grafik dua sumbu)")
        e1, e2 = st.columns(2)
        with e1:
            fig = go.Figure(go.Scatter(x=keval["k"], y=keval["inertia"], mode="lines+markers",
                                       line=dict(color="#D4711A", width=2.5), marker=dict(size=9, color="#D4711A",
                                       line=dict(color="#fff", width=2)),
                                       hovertemplate="k=%{x}<br>Inertia %{y:,.0f}<extra></extra>"))
            style(fig, 260)
            fig.update_layout(title=dict(text="Elbow (inertia, makin rendah makin rapat)", font=dict(size=13, color=MUTED)),
                              margin=dict(l=4, r=12, t=36, b=4))
            fig.update_xaxes(dtick=1, title=dict(text="Jumlah segmen (k)", font=dict(color=MUTED, size=12)))
            fig.update_yaxes(showgrid=True, gridcolor=GRID, tickfont=dict(color=MUTED, size=12))
            show(fig)
        with e2:
            colors_ = ["#A3281F" if k_ == len(SEGS) else ACCENT_SOFT for k_ in keval["k"]]
            fig = go.Figure(go.Bar(x=keval["k"], y=keval["silhouette"], marker_color=colors_,
                                   text=[fmt_dec(v, 2) for v in keval["silhouette"]], textposition="outside",
                                   cliponaxis=False, hovertemplate="k=%{x}<br>Silhouette %{y:.3f}<extra></extra>"))
            style(fig, 260)
            fig.update_layout(title=dict(text="Silhouette (makin tinggi makin terpisah)", font=dict(size=13, color=MUTED)),
                              margin=dict(l=4, r=12, t=36, b=4), bargap=0.35)
            fig.update_xaxes(dtick=1, showgrid=False, title=dict(text="Jumlah segmen (k)", font=dict(color=MUTED, size=12)))
            fig.update_yaxes(showgrid=True, gridcolor=GRID, range=[0, keval["silhouette"].max() * 1.25],
                             tickfont=dict(color=MUTED, size=12))
            show(fig)
        best = keval.loc[keval["silhouette"].idxmax()]
        if int(best["k"]) == len(SEGS):
            pilih = (f"k = {len(SEGS)} juga memiliki Silhouette tertinggi ({fmt_dec(best['silhouette'], 2)}), "
                     "sehingga pilihan ini didukung kedua ukuran.")
        else:
            pilih = (f"Silhouette tertinggi ada pada k = {int(best['k'])} ({fmt_dec(best['silhouette'], 2)}), sedangkan "
                     f"k = {len(SEGS)} mendapat {fmt_dec(sil, 2)}. Selisihnya kecil, dan k = {len(SEGS)} dipilih agar "
                     "tiap segmen cukup besar serta mudah diterjemahkan menjadi strategi bisnis.")
        read(f"Batang merah adalah pilihan k = {len(SEGS)}. {pilih} "
             "Kurva elbow melandai bertahap, tanpa patahan yang tegas.")

# ============================ TAB 3: PENYEBAB CHURN =========================
with tab3:
    c1, c2 = st.columns([1.15, 1])
    with c1, card("factor"):
        title("Churn rate menurut karakteristik pelanggan", "Pilih karakteristik yang ingin dibandingkan")
        choice = st.selectbox("Karakteristik", list(FACTORS), label_visibility="collapsed", key="factor_sel")
        col = FACTORS[choice]
        g = df.groupby(col).agg(rate=("Churn", lambda s: (s == "Yes").mean() * 100),
                                n=("Churn", "size")).reset_index()
        g[col] = g[col].astype(str)
        g = (g.set_index(col).loc[order_of(col, g[col])].reset_index() if col in ORDERS
             else g.sort_values("rate", ascending=False))
        g["label"] = g[col].map(VALMAP).fillna(g[col])
        fig = go.Figure(go.Bar(
            y=g["label"], x=g["rate"], orientation="h",
            marker_color=[ACCENT if v > churn_rate else ACCENT_SOFT for v in g["rate"]],
            text=[fmt_pct(v) for v in g["rate"]], textposition="outside", cliponaxis=False,
            customdata=g["n"], hovertemplate="<b>%{y}</b><br>Churn %{x:.1f}%<br>%{customdata:,} pelanggan<extra></extra>"))
        style(fig, 400)
        fig.update_layout(margin=dict(l=4, r=12, t=26, b=4), bargap=0.45)
        fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, g["rate"].max() * 1.25])
        fig.update_yaxes(autorange="reversed")
        fig.add_vline(x=churn_rate, line_dash="dash", line_color="#B9A894", line_width=1.5, layer="below",
                      annotation_text=f"Rata-rata {fmt_pct(churn_rate)}", annotation_position="top",
                      annotation_font=dict(color=MUTED, size=12))
        show(fig)
        t = g.iloc[g["rate"].values.argmax()]
        b = g.iloc[g["rate"].values.argmin()]
        read(f"Kelompok <b>{t['label']}</b> paling rawan: churn {fmt_pct(t['rate'])} "
             f"({fmt_dec(t['rate'] / churn_rate)}× rata-rata, {fmt_int(t['n'])} pelanggan), sedangkan "
             f"<b>{b['label']}</b> paling stabil ({fmt_pct(b['rate'])}). Batang gelap = di atas rata-rata. "
             "Ini hubungan statistik, bukan bukti sebab-akibat.")
    with c2, card("imp"):
        title("Faktor yang paling berpengaruh pada prediksi churn",
              "Kontribusi relatif tiap faktor di model (bukan hubungan sebab-akibat)")
        topn = st.slider("Jumlah faktor ditampilkan", 3, len(imp), min(10, len(imp)), key="topn")
        it = imp.head(topn).copy()
        it["label"] = it["feature"].map(nice)
        fig = go.Figure(go.Bar(
            y=it["label"], x=it["importance"], orientation="h", marker_color="#D4711A",
            hovertemplate="<b>%{y}</b><br>Kontribusi %{x:.1%}<extra></extra>"))
        style(fig, 40 + 34 * topn)
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(autorange="reversed")
        show(fig)
        top3 = imp.head(3)
        read(f"Tiga faktor teratas, <b>{', '.join(nice(f) for f in top3['feature'])}</b>, bersama-sama menjelaskan "
             f"{fmt_pct(top3['importance'].sum() * 100, 0)} keputusan model. Faktor yang berkaitan dengan "
             "<i>lama berlangganan</i>, <i>tagihan</i>, dan <i>jenis kontrak</i> dapat dijadikan pemicu tindakan retensi.")

    st.markdown("")
    with card("imptable"):
        title("Detail feature importance",
              "Kolom Persentase = kontribusi faktor; Kumulatif % = akumulasi dari faktor teratas ke bawah")
        t_ = imp.copy()
        t_["Feature"] = t_["feature"].map(nice)
        t_["Importance"] = t_["importance"]
        t_["Persentase"] = t_["importance"] * 100
        t_["Kumulatif %"] = t_["Persentase"].cumsum()
        t_ = t_[["Feature", "Importance", "Persentase", "Kumulatif %"]]
        show_df(gradient(t_.style, ["Importance"], deep=True).format(
            {"Importance": lambda v: fmt_dec(v, 4), "Persentase": lambda v: fmt_dec(v, 2) + "%",
             "Kumulatif %": lambda v: fmt_dec(v, 2) + "%"}),
            hide_index=True, height=35 * (len(t_) + 1) + 3)
        n50 = int((t_["Kumulatif %"] < 50).sum()) + 1
        half = (f"setengah pengaruh pertama terkumpul pada <b>{n50} faktor teratas</b>"
                if t_["Kumulatif %"].max() >= 50 else
                f"{len(t_)} faktor teratas baru menjelaskan {fmt_pct(t_['Kumulatif %'].max(), 0)}")
        read(f"Importance adalah bobot mentah dari model; Persentase mengubahnya menjadi porsi, dan Kumulatif % "
             f"menunjukkan seberapa banyak yang sudah dijelaskan: {half}. "
             f"Hanya {len(t_)} faktor teratas yang ditampilkan.")

    st.markdown("")
    with card("model"):
        title("Seberapa andal prediksi risiko?",
              "Diuji dengan validasi silang 5-lipatan: setiap pelanggan diprediksi oleh model yang belum pernah melihatnya")
        mc = st.columns(4)
        mc[0].markdown(kpi("Recall", fmt_pct(M["recall"] * 100, 0),
                           f"dari 100 pelanggan yang churn, {M['recall'] * 100:.0f} berhasil ditandai"),
                       unsafe_allow_html=True)
        mc[1].markdown(kpi("Precision", fmt_pct(M["precision"] * 100, 0),
                           f"dari 100 yang ditandai churn, {M['precision'] * 100:.0f} benar-benar churn"),
                       unsafe_allow_html=True)
        mc[2].markdown(kpi("AUC", fmt_dec(M["auc"], 2), "kemampuan mengurutkan risiko (0,5 = acak, 1 = sempurna)"),
                       unsafe_allow_html=True)
        mc[3].markdown(kpi("Akurasi", fmt_pct(M["accuracy"] * 100, 0), "persentase prediksi yang tepat"),
                       unsafe_allow_html=True)
        if all(k_ in M for k_ in ("tn", "fp", "fn", "tp")):
            read(f"Dari {fmt_int(M['tp'] + M['fn'])} pelanggan yang benar-benar churn, model menandai "
                 f"{fmt_int(M['tp'])} dan melewatkan {fmt_int(M['fn'])}. Harga yang dibayar: {fmt_int(M['fp'])} "
                 "pelanggan yang ditandai berisiko sebenarnya bertahan. Model sengaja dibuat sensitif karena melewatkan "
                 "pelanggan yang akan pergi lebih mahal daripada menghubungi pelanggan yang sebenarnya aman.")

# ============================ TAB 4: PELANGGAN BERISIKO =====================
with tab4:
    with card("riskdist"):
        title("Sebaran tingkat risiko pelanggan aktif per segmen",
              "Persentase pelanggan aktif (belum churn) di setiap tingkat risiko")
        ct = pd.crosstab(active["Segment"], active["risk_tier"], normalize="index") * 100
        fig = go.Figure()
        for tier in ["Rendah", "Sedang", "Tinggi"]:
            vals = [ct.loc[s, tier] if (s in ct.index and tier in ct.columns) else 0 for s in SEGS]
            fig.add_trace(go.Bar(
                y=SEGS, x=vals, name=tier, orientation="h",
                marker=dict(color=RISK_COLORS[tier], line=dict(color="#fff", width=2)),
                text=[fmt_pct(v, 0) if v >= 6 else "" for v in vals], textposition="inside",
                insidetextanchor="middle",
                textfont=dict(color="#fff" if tier == "Tinggi" else INK, size=12),
                hovertemplate=f"<b>%{{y}}</b><br>Risiko {tier}: %{{x:.1f}}%<extra></extra>"))
        style(fig, 60 + 52 * len(SEGS), legend=True)
        fig.update_layout(barmode="stack", legend=dict(orientation="h", y=1.12, x=0, font=dict(color=INK, size=13),
                                                       traceorder="normal"),
                          margin=dict(l=4, r=12, t=34, b=4))
        fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, 100])
        fig.update_yaxes(autorange="reversed")
        show(fig)
        share_hi = (high["Segment"].value_counts(normalize=True) * 100)
        ct_hi = ct["Tinggi"] if "Tinggi" in ct.columns else pd.Series(dtype=float)
        s_hi = ct_hi.idxmax() if len(ct_hi) else SEGS[0]
        read(f"Risiko tinggi menumpuk di <b>{s_hi}</b> ({fmt_pct(ct_hi.get(s_hi, 0), 0)} pelanggan aktifnya), "
             f"dan segmen ini menyumbang {fmt_pct(share_hi.get(s_hi, 0), 0)} dari seluruh pelanggan aktif berisiko tinggi. "
             "Sebaliknya, segmen dengan dominasi warna terang praktis aman dan tidak perlu program khusus.")

    st.markdown("")
    with card("riskfilter"):
        title("Daftar pelanggan aktif prioritas", "Atur filter untuk menyusun daftar kontak program retensi")
        f1, f2 = st.columns([2, 1.4])
        sel_seg = f1.multiselect("Segmen", SEGS, default=SEGS, key="rk_seg")
        sel_tier = f2.multiselect("Tingkat risiko", ["Tinggi", "Sedang", "Rendah"], default=["Tinggi"], key="rk_tier")
        f3, f4, f5 = st.columns([1.5, 1.5, 1])
        tmin, tmax = int(active["tenure"].min()), int(active["tenure"].max())
        ten_rng = f3.slider("Lama berlangganan (bulan)", tmin, tmax, (tmin, tmax), key="rk_ten")
        contracts = f4.multiselect("Kontrak", ["Month-to-month", "One year", "Two year"],
                                   default=["Month-to-month", "One year", "Two year"], key="rk_con",
                                   format_func=lambda v: VALMAP.get(v, v))
        sort_by = f5.selectbox("Urutkan", ["Skor risiko", "Tagihan", "Lama berlangganan"], key="rk_sort")
        view = active[active["Segment"].isin(sel_seg) & active["risk_tier"].isin(sel_tier)
                      & active["tenure"].between(*ten_rng) & active["Contract"].isin(contracts)]
        sort_col, asc = {"Skor risiko": ("churn_proba", False), "Tagihan": ("MonthlyCharges", False),
                         "Lama berlangganan": ("tenure", True)}[sort_by]
        view = view.sort_values(sort_col, ascending=asc)

        k = st.columns(3)
        k[0].markdown(kpi("Pelanggan terpilih", fmt_int(len(view)), "aktif, sesuai filter", True), unsafe_allow_html=True)
        k[1].markdown(kpi("Tagihan bulanan", f"{D}{fmt_int(view['MonthlyCharges'].sum())}",
                          f"{fmt_pct(view['MonthlyCharges'].sum() / active['MonthlyCharges'].sum() * 100)} dari tagihan "
                          "pelanggan aktif"), unsafe_allow_html=True)
        k[2].markdown(kpi("Lama berlangganan", f"{view['tenure'].mean():.0f} bln" if len(view) else "-",
                          "rata-rata pelanggan terpilih"), unsafe_allow_html=True)
        st.markdown("")

        if view.empty:
            st.info("Tidak ada pelanggan yang cocok dengan filter ini.")
        else:
            out = view[["customerID", "Segment", "risk_tier", "churn_proba", "tenure", "Contract",
                        "InternetService", "PaymentMethod", "MonthlyCharges"]].copy()
            out.columns = ["ID Pelanggan", "Segmen", "Risiko", "Skor risiko", "Lama (bln)", "Kontrak",
                           "Internet", "Pembayaran", "Tagihan/bln"]
            tint = {"Tinggi": "background-color:#F6D5CF;color:#8F2B20;font-weight:700",
                    "Sedang": "background-color:#FBE5C8;color:#8A5200;font-weight:700",
                    "Rendah": "background-color:#D7EFEA;color:#0E6B66;font-weight:700"}
            sty = map_style(out.style, lambda v: tint.get(v, ""), ["Risiko"])
            show_df(sty, hide_index=True, height=420, column_config={
                "Skor risiko": st.column_config.ProgressColumn("Skor risiko", min_value=0.0, max_value=1.0, format="%.2f"),
                "Tagihan/bln": st.column_config.NumberColumn("Tagihan/bln", format="$%.2f")})
            st.download_button("Unduh daftar (CSV)", out.to_csv(index=False).encode("utf-8"),
                               "pelanggan_berisiko.csv", "text/csv")
            top_con = view["Contract"].value_counts(normalize=True)
            read(f"Daftar ini berisi <b>{fmt_int(len(view))}</b> pelanggan; "
                 f"{fmt_pct(top_con.iloc[0] * 100, 0)} di antaranya berkontrak <b>{VALMAP.get(top_con.index[0], top_con.index[0])}</b>. "
                 "Skor dipakai untuk <b>mengurutkan prioritas</b>, bukan peluang churn yang literal. "
                 "Pelanggan teratas adalah kandidat pertama untuk dihubungi.")

# ============================ TAB 5: CARI SEGMEN ============================
with tab5:
    feats, mu, sd, cen = centroids(df)
    with card("finder"):
        title("Cari segmen sebuah pelanggan",
              "Masukkan profil pelanggan; dashboard menentukan segmen terdekat dengan cara yang sama seperti K-Means")
        i1, i2, i3 = st.columns(3)
        ten = i1.slider("Lama berlangganan (bulan)", 0, 72, 12, key="f_ten")
        mon = i1.slider("Tagihan bulanan ($)", 18.0, 120.0, 70.0, 0.5, key="f_mon")
        nsv = i2.slider("Jumlah layanan tambahan (0–6)", 0, 6, 2, key="f_svc")
        con = i2.radio("Kontrak", ["Month-to-month", "One year", "Two year"], horizontal=True, key="f_con",
                       format_func=lambda v: VALMAP.get(v, v))
        fib = i3.checkbox("Pengguna internet fiber optic", key="f_fib")
        aut = i3.checkbox("Bayar otomatis (kartu/transfer bank)", key="f_aut")
        sen = i3.checkbox("Lansia", key="f_sen")
        fam = i3.checkbox("Punya pasangan / tanggungan", key="f_fam")
        tot = ten * mon
        x = pd.Series({"tenure": ten, "MonthlyCharges": mon, "TotalCharges": tot, "n_services": nsv,
                       "contract_len": {"Month-to-month": 1, "One year": 12, "Two year": 24}[con],
                       "is_fiber": int(fib), "auto_pay": int(aut), "SeniorCitizen": int(sen), "has_family": int(fam)})
        zx = (x[FEAT_COLS] - mu) / sd
        dist = np.sqrt(((cen - zx) ** 2).sum(axis=1)).reindex(SEGS)
        pick = dist.idxmin()
        st.markdown("")
        r1, r2 = st.columns([1, 1.2])
        with r1:
            r = P.loc[pick]
            H(f"""
            <div class="result" style="border-top:5px solid {SEG_COLOR[pick]}">
            <div class="sub" style="margin:0">Segmen terdekat</div>
            <div class="name">{pick}</div>
            <div class="meta" style="color:{MUTED};font-size:.88rem;margin:6px 0 10px">
            Churn rate segmen ini <b>{fmt_pct(r['churn_rate'])}</b> (rata-rata semua pelanggan {fmt_pct(churn_rate)}).
            Total tagihan diperkirakan {D}{fmt_int(tot)} (lama berlangganan × tagihan bulanan).</div>
            <div class="rec" style="background:{BG};border-radius:10px;padding:10px 12px;font-size:.88rem;line-height:1.5">
            <b>Strategi:</b> {r['rekomendasi']}</div>
            </div>
            """)
        with r2:
            order = dist.sort_values().index.tolist()
            fig = go.Figure(go.Bar(
                y=order, x=dist[order], orientation="h",
                marker_color=[SEG_COLOR[s] if s == pick else ACCENT_SOFT for s in order],
                text=[fmt_dec(dist[s], 2) for s in order], textposition="outside", cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Jarak ke pusat segmen %{x:.2f}<extra></extra>"))
            style(fig, 60 + 50 * len(SEGS))
            fig.update_layout(title=dict(text="Jarak ke pusat segmen (makin pendek makin mirip)",
                                         font=dict(size=13, color=MUTED)), margin=dict(l=4, r=12, t=34, b=4),
                              bargap=0.4)
            fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, dist.max() * 1.2])
            fig.update_yaxes(autorange="reversed")
            show(fig)
        srt = dist.sort_values()
        margin_ = srt.iloc[1] - srt.iloc[0] if len(srt) > 1 else 0
        yakin = "tegas" if margin_ > 0.5 else "tipis (pelanggan berada di perbatasan dua segmen)"
        read(f"Pelanggan ini paling mirip dengan <b>{pick}</b>; selisih jaraknya dari segmen terdekat kedua "
             f"({srt.index[1]}) adalah {fmt_dec(margin_, 2)}, jadi kecocokannya {yakin}. "
             "Gunakan untuk calon pelanggan baru atau simulasi: ubah slider dan lihat segmennya berpindah.")

# ============================ METODOLOGI ====================================
st.markdown("")
with st.expander("Metodologi dan catatan penting"):
    st.markdown(f"""
- **Definisi churn:** pelanggan yang berhenti berlangganan dalam sebulan terakhir. *Pelanggan aktif* = belum churn.
- **Segmentasi:** K-Means dengan {len(SEGS)} segmen pada 9 fitur yang distandarkan (lama berlangganan, tagihan bulanan,
  total tagihan, jumlah layanan tambahan, lama kontrak, pengguna fiber, bayar otomatis, lansia, punya keluarga).
- **Kualitas segmen:** Silhouette Score **{fmt_dec(sil, 2)}**. Nilai ini menandakan batas antarsegmen tidak tegas, hal yang
  wajar pada data pelanggan. Gunakan segmen sebagai kerangka prioritas, bukan sebagai batas mutlak.
- **Skor risiko:** Random Forest dengan validasi silang 5-lipatan. Tingkat risiko: Rendah (≤ 0,30),
  Sedang (di atas 0,30 sampai 0,60), Tinggi (di atas 0,60). Skor untuk mengurutkan, bukan probabilitas literal.
- **Faktor pengaruh** menunjukkan kontribusi di model, bukan sebab-akibat.
- **Cari Segmen** menempatkan pelanggan ke pusat segmen terdekat pada fitur terstandar, sama seperti aturan K-Means.
- **Data** adalah potret satu periode; pantau ulang secara berkala.
""")

H(f"""
<div class="footer">
<div class="t">{TITLE}</div>
<div class="c">Created by {AUTHOR} &nbsp;|&nbsp; Powered by Streamlit &amp; Python</div>
</div>
""")
