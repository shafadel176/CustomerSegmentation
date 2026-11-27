import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, roc_auc_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# KONFIGURASI HALAMAN & COLOR PALETTE
# ============================================================
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Color Palette dari foto (Autumn/Warm Tones)
CAMEL_COAT = "#C6B39A"
BOHO = "#7B694E"
RUBINE = "#8D3A3C"
TAMARIND = "#3B1319"
ITALIAN_ROAST = "#2B0B0F"
CREAM_LIGHT = "#F5F0E8"
WHITE_SOFT = "#FAF8F5"

# Custom CSS
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;600;700&family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main {{
        background-color: {WHITE_SOFT};
        font-family: 'Inter', sans-serif;
    }}
    
    .stApp {{
        background-color: {WHITE_SOFT};
    }}
    
    h1, h2, h3 {{
        font-family: 'Playfair Display', serif;
        color: {TAMARIND};
    }}
    
    .header-container {{
        background: linear-gradient(135deg, {ITALIAN_ROAST} 0%, {TAMARIND} 50%, {RUBINE} 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(43, 11, 15, 0.15);
    }}
    
    .header-title {{
        font-family: 'Playfair Display', serif;
        font-size: 2.8rem;
        font-weight: 700;
        color: {CAMEL_COAT};
        margin-bottom: 0.3rem;
        letter-spacing: 1px;
    }}
    
    .header-subtitle {{
        font-family: 'Inter', sans-serif;
        font-size: 1.1rem;
        color: {BOHO};
        font-weight: 300;
        margin-bottom: 1rem;
        opacity: 0.9;
    }}
    
    .creator-name {{
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        color: {CAMEL_COAT};
        font-weight: 400;
        opacity: 0.8;
        letter-spacing: 2px;
        text-transform: uppercase;
    }}
    
    .metric-card {{
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid {RUBINE};
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        transition: transform 0.2s;
    }}
    
    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
    }}
    
    .metric-label {{
        font-size: 0.8rem;
        color: {BOHO};
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }}
    
    .metric-value {{
        font-size: 2rem;
        font-weight: 700;
        color: {TAMARIND};
        font-family: 'Playfair Display', serif;
    }}
    
    .section-header {{
        background: linear-gradient(90deg, {TAMARIND}, {RUBINE});
        color: {CAMEL_COAT};
        padding: 1rem 1.5rem;
        border-radius: 10px;
        margin: 2rem 0 1.5rem 0;
        font-family: 'Playfair Display', serif;
        font-size: 1.4rem;
        font-weight: 600;
    }}
    
    .segment-card {{
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        border-top: 4px solid {BOHO};
    }}
    
    .recommendation-box {{
        background: linear-gradient(135deg, {CREAM_LIGHT}, white);
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 4px solid {RUBINE};
        margin: 0.5rem 0;
    }}
    
    div[data-testid="stMetric"] {{
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }}
    
    .css-1d391kg {{
        background-color: {ITALIAN_ROAST};
    }}
    
    .stSidebar {{
        background-color: {ITALIAN_ROAST};
    }}
    
    .stSidebar .stMarkdown {{
        color: {CAMEL_COAT};
    }}
    
    div[data-testid="stSidebar"] {{
        background-color: {ITALIAN_ROAST};
    }}
    
    .sidebar-text {{
        color: {CAMEL_COAT} !important;
    }}
</style>
""", unsafe_allow_html=True)

# ============================================================
# FUNGSI PEMROSESAN DATA (sama seperti notebook)
# ============================================================
@st.cache_data
def load_and_process_data():
    """Load dan process data Telco Customer Churn"""
    PATH = "/kaggle/input/datasets/blastchar/telco-customer-churn/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    try:
        df = pd.read_csv(PATH)
    except:
        # Fallback: generate sample data jika file tidak ada
        st.warning("File data tidak ditemukan. Menggunakan data sample untuk demonstrasi.")
        return generate_sample_data()
    
    # Cleaning
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop_duplicates()
    df["Churn_num"] = (df["Churn"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                                labels=["0-12", "13-24", "25-48", "49-72"])
    
    return df

def generate_sample_data():
    """Generate sample data untuk demonstrasi"""
    np.random.seed(42)
    n = 7043
    
    data = {
        'customerID': [f"{i:04d}-XXXX" for i in range(n)],
        'gender': np.random.choice(['Male', 'Female'], n),
        'SeniorCitizen': np.random.choice([0, 1], n, p=[0.84, 0.16]),
        'Partner': np.random.choice(['Yes', 'No'], n, p=[0.48, 0.52]),
        'Dependents': np.random.choice(['Yes', 'No'], n, p=[0.30, 0.70]),
        'tenure': np.random.randint(0, 73, n),
        'PhoneService': np.random.choice(['Yes', 'No'], n, p=[0.90, 0.10]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n, p=[0.34, 0.44, 0.22]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n, p=[0.55, 0.25, 0.20]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n, p=[0.60, 0.40]),
        'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], n),
        'MonthlyCharges': np.random.uniform(18, 119, n).round(2),
        'TotalCharges': np.random.uniform(0, 8700, n).round(2),
        'Churn': np.random.choice(['Yes', 'No'], n, p=[0.27, 0.73])
    }
    
    df = pd.DataFrame(data)
    df["Churn_num"] = (df["Churn"] == "Yes").astype(int)
    df["TenureGroup"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                                labels=["0-12", "13-24", "25-48", "49-72"])
    return df

@st.cache_data
def perform_clustering(df):
    """Melakukan K-Means Clustering"""
    SERVICES = ["OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]
    feat = pd.DataFrame(index=df.index)
    feat["tenure"] = df["tenure"]
    feat["MonthlyCharges"] = df["MonthlyCharges"]
    feat["TotalCharges"] = df["TotalCharges"]
    feat["n_services"] = (df[SERVICES] == "Yes").sum(axis=1)
    feat["contract_len"] = df["Contract"].map({"Month-to-month": 1, "One year": 12, "Two year": 24})
    feat["is_fiber"] = (df["InternetService"] == "Fiber optic").astype(int)
    feat["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    feat["SeniorCitizen"] = df["SeniorCitizen"]
    feat["has_family"] = ((df["Partner"] == "Yes") | (df["Dependents"] == "Yes")).astype(int)
    
    X = StandardScaler().fit_transform(feat)
    
    # K-Means dengan K=4
    K = 4
    km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
    feat["Segment"] = km.labels_
    
    # PCA untuk visualisasi
    pca = PCA(n_components=2, random_state=42)
    comp = pca.fit_transform(X)
    
    return feat, X, km, comp, pca

@st.cache_data
def create_segment_profile(df, feat):
    """Membuat profil segment"""
    prof = feat.groupby("Segment").agg(
        jumlah=("tenure", "size"),
        avg_tenure=("tenure", "mean"),
        avg_monthly=("MonthlyCharges", "mean"),
        avg_total=("TotalCharges", "mean"),
        avg_services=("n_services", "mean"),
        avg_contract=("contract_len", "mean"),
        pct_fiber=("is_fiber", "mean"),
        pct_autopay=("auto_pay", "mean"),
        pct_senior=("SeniorCitizen", "mean"),
        pct_family=("has_family", "mean")
    )
    prof["churn_rate"] = df.groupby(feat["Segment"])["Churn_num"].mean()
    prof["pct_pelanggan"] = prof["jumlah"] / prof["jumlah"].sum()
    
    for c in ["pct_fiber","pct_autopay","pct_senior","pct_family","churn_rate","pct_pelanggan"]:
        prof[c] *= 100
    prof = prof.round(2)
    
    # Penamaan segment
    names = {}
    med_t, med_m = prof.avg_tenure.median(), prof.avg_monthly.median()
    for s, r in prof.iterrows():
        if r.churn_rate >= prof.churn_rate.quantile(0.75):
            tag = "Berisiko Tinggi"
        elif r.avg_tenure >= med_t and r.avg_monthly >= med_m:
            tag = "Loyal Premium"
        elif r.avg_tenure >= med_t:
            tag = "Loyal Hemat"
        elif r.avg_monthly >= med_m:
            tag = "Baru Bernilai Tinggi"
        else:
            tag = "Baru Basic"
        names[s] = f"S{s} - {tag}"
    
    REKOMENDASI = {
        "Berisiko Tinggi": "Diskon/upgrade ke kontrak 1-2 tahun, hubungi proaktif, trial TechSupport & OnlineSecurity.",
        "Loyal Premium": "Program loyalitas, layanan prioritas, bundling eksklusif.",
        "Loyal Hemat": "Upselling layanan tambahan secara bertahap.",
        "Baru Bernilai Tinggi": "Onboarding intensif, dorong autopay dan kontrak tahunan.",
        "Baru Basic": "Edukasi layanan dan promo bundling murah."
    }
    
    prof["nama_segmen"] = prof.index.map(names)
    prof["rekomendasi"] = prof["nama_segmen"].map(
        lambda n: next(v for k, v in REKOMENDASI.items() if k in n)
    )
    
    return prof, names

@st.cache_data
def train_churn_model(df):
    """Melatih model prediksi churn"""
    d = df.drop(columns=["customerID", "Churn_num", "TenureGroup"])
    y = (d.pop("Churn") == "Yes").astype(int)
    Xm = pd.get_dummies(d, drop_first=True)
    
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                 class_weight="balanced", random_state=42, n_jobs=-1)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    proba = cross_val_predict(rf, Xm, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    metrics = {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "auc": round(roc_auc_score(y, proba), 4)
    }
    
    rf.fit(Xm, y)
    imp = pd.Series(rf.feature_importances_, index=Xm.columns).sort_values(ascending=False)
    
    return metrics, imp, proba

# ============================================================
# MAIN APP
# ============================================================
def main():
    # Load data
    df = load_and_process_data()
    feat, X, km, comp, pca = perform_clustering(df)
    prof, names = create_segment_profile(df, feat)
    metrics, imp, proba = train_churn_model(df)
    
    # Tambahkan segment ke dataframe
    df["Segment"] = feat["Segment"].map(names)
    df["PC1"] = comp[:, 0]
    df["PC2"] = comp[:, 1]
    df["churn_proba"] = proba.round(4)
    df["risk_tier"] = pd.cut(df["churn_proba"], [-0.01, 0.3, 0.6, 1.0],
                              labels=["Rendah", "Sedang", "Tinggi"])
    
    # ============================================================
    # HEADER
    # ============================================================
    st.markdown("""
    <div class="header-container">
        <div class="header-title">🎯 Customer Segmentation Dashboard</div>
        <div class="header-subtitle">Analisis Segmentasi Pelanggan & Prediksi Churn - Telco Industry</div>
        <div class="creator-name">Created by: Shafadel Lestariyan Liany</div>
    </div>
    """, unsafe_allow_html=True)
    
    # ============================================================
    # SIDEBAR NAVIGATION
    # ============================================================
    st.sidebar.markdown(f"""
    <div style="padding: 1rem; background: {TAMARIND}; border-radius: 10px; margin-bottom: 1rem;">
        <h3 style="color: {CAMEL_COAT}; margin: 0; font-family: 'Playfair Display', serif;">📊 Navigasi</h3>
    </div>
    """, unsafe_allow_html=True)
    
    page = st.sidebar.radio(
        "Pilih Halaman:",
        ["🏠 Overview", "👥 Segmentasi Pelanggan", "📊 Profil Segment", "🔮 Prediksi Churn", "📈 Feature Importance"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"""
    <div style="color: {CAMEL_COAT}; font-size: 0.85rem; padding: 0.5rem;">
        <strong>Color Palette:</strong><br>
        🟤 Camel Coat<br>
        🟫 Boho<br>
        🟥 Rubine<br>
        🟪 Tamarind<br>
        ⬛ Italian Roast
    </div>
    """, unsafe_allow_html=True)
    
    # ============================================================
    # PAGE: OVERVIEW
    # ============================================================
    if page == "🏠 Overview":
        st.markdown('<div class="section-header">📋 Ringkasan Eksekutif</div>', unsafe_allow_html=True)
        
        # Metrics Cards
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Total Pelanggan</div>
                <div class="metric-value">{len(df):,}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Jumlah Segment</div>
                <div class="metric-value">{prof.shape[0]}</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            churn_rate = df["Churn_num"].mean() * 100
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Churn Rate</div>
                <div class="metric-value">{churn_rate:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Model Accuracy</div>
                <div class="metric-value">{metrics['accuracy']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col5:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Model AUC-ROC</div>
                <div class="metric-value">{metrics['auc']*100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Two columns layout
        col_left, col_right = st.columns([1.5, 1])
        
        with col_left:
            st.markdown("### 📊 Distribusi Churn per Kategori")
            
            fig, axes = plt.subplots(2, 3, figsize=(16, 8))
            fig.patch.set_facecolor(WHITE_SOFT)
            
            categories = ["Contract", "InternetService", "PaymentMethod", "TenureGroup", "TechSupport", "SeniorCitizen"]
            colors_palette = [RUBINE, BOHO, TAMARIND, CAMEL_COAT, "#A0522D", "#8B4513"]
            
            for ax, col in zip(axes.ravel(), categories):
                churn_by_cat = df.groupby(col, observed=True)["Churn_num"].mean() * 100
                bars = ax.bar(churn_by_cat.index, churn_by_cat.values, color=colors_palette[:len(churn_by_cat)], alpha=0.85)
                ax.set_title(f"Churn Rate (%) - {col}", fontsize=10, fontweight='bold', color=TAMARIND)
                ax.set_xlabel("")
                ax.tick_params(axis="x", rotation=30, labelsize=8)
                ax.set_facecolor(CREAM_LIGHT)
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            st.pyplot(fig)
        
        with col_right:
            st.markdown("### 🎯 Distribusi Segment Pelanggan")
            
            fig_pie = go.Figure(data=[go.Pie(
                labels=prof["nama_segmen"].values,
                values=prof["jumlah"].values,
                hole=0.4,
                marker=dict(colors=[RUBINE, BOHO, CAMEL_COAT, TAMARIND]),
                textinfo='label+percent',
                textfont=dict(size=11, color=ITALIAN_ROAST)
            )])
            
            fig_pie.update_layout(
                font=dict(family='Inter', size=12),
                margin=dict(t=30, b=30, l=30, r=30),
                paper_bgcolor=WHITE_SOFT,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            
            st.plotly_chart(fig_pie, use_container_width=True)
            
            # Churn correlation heatmap
            st.markdown("### 🔥 Korelasi Fitur Numerik")
            corr_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn_num"]
            corr_matrix = df[corr_cols].corr()
            
            fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
            sns.heatmap(corr_matrix, annot=True, cmap='RdYlBu_r', fmt='.2f', 
                       center=0, ax=ax_corr, 
                       annot_kws={'size': 10, 'color': ITALIAN_ROAST})
            ax_corr.set_facecolor(CREAM_LIGHT)
            plt.title('Korelasi Fitur Numerik', fontsize=12, fontweight='bold', color=TAMARIND)
            st.pyplot(fig_corr)
    
    # ============================================================
    # PAGE: SEGMENTASI PELANGGAN
    # ============================================================
    elif page == "👥 Segmentasi Pelanggan":
        st.markdown('<div class="section-header">👥 Visualisasi Segmentasi Pelanggan (PCA)</div>', unsafe_allow_html=True)
        
        col_viz1, col_viz2 = st.columns([2, 1])
        
        with col_viz1:
            st.markdown("### 🗺️ Peta Segment Pelanggan")
            
            fig_pca = px.scatter(
                df, x="PC1", y="PC2", color="Segment",
                color_discrete_map={v: c for v, c in zip(
                    prof["nama_segmen"].values,
                    [RUBINE, BOHO, CAMEL_COAT, TAMARIND]
                )},
                title="Segmentasi Pelanggan (PCA - 2 Komponen Utama)",
                labels={"PC1": f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)",
                       "PC2": f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)"},
                opacity=0.7,
                size_max=10
            )
            
            fig_pca.update_layout(
                font=dict(family='Inter', size=12),
                paper_bgcolor=WHITE_SOFT,
                plot_bgcolor=CREAM_LIGHT,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
                height=500
            )
            
            st.plotly_chart(fig_pca, use_container_width=True)
        
        with col_viz2:
            st.markdown("### 📊 Evaluasi Jumlah Cluster")
            
            # Calculate silhouette scores for different k
            ks_range = range(2, 9)
            inertia_list = []
            silhouette_list = []
            
            for k in ks_range:
                km_temp = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
                inertia_list.append(km_temp.inertia_)
                sil_score = silhouette_score(X, km_temp.labels_, sample_size=min(5000, len(X)), random_state=42)
                silhouette_list.append(sil_score)
            
            fig_eval = make_subplots(rows=1, cols=2, subplot_titles=("Elbow Method (Inertia)", "Silhouette Score"))
            
            fig_eval.add_trace(
                go.Scatter(x=list(ks_range), y=inertia_list, mode='lines+markers',
                          name='Inertia', line=dict(color=RUBINE, width=3),
                          marker=dict(size=10, color=RUBINE)),
                row=1, col=1
            )
            
            fig_eval.add_trace(
                go.Scatter(x=list(ks_range), y=silhouette_list, mode='lines+markers',
                          name='Silhouette', line=dict(color=BOHO, width=3),
                          marker=dict(size=10, color=BOHO)),
                row=1, col=2
            )
            
            fig_eval.update_layout(
                height=400,
                paper_bgcolor=WHITE_SOFT,
                plot_bgcolor=CREAM_LIGHT,
                font=dict(family='Inter', size=11),
                showlegend=False
            )
            
            st.plotly_chart(fig_eval, use_container_width=True)
            
            st.info(f"**K=4 dipilih** berdasarkan analisis Elbow & Silhouette Score", icon="💡")
        
        # Segment distribution bar chart
        st.markdown("### 📈 Distribusi Pelanggan per Segment")
        
        fig_bar = px.bar(
            prof.reset_index(),
            x="nama_segmen",
            y="jumlah",
            color="nama_segmen",
            color_discrete_map={v: c for v, c in zip(
                prof["nama_segmen"].values,
                [RUBINE, BOHO, CAMEL_COAT, TAMARIND]
            )},
            labels={"nama_segmen": "Segment", "jumlah": "Jumlah Pelanggan"},
            text="jumlah"
        )
        
        fig_bar.update_layout(
            paper_bgcolor=WHITE_SOFT,
            plot_bgcolor=CREAM_LIGHT,
            font=dict(family='Inter', size=12),
            showlegend=False,
            height=400
        )
        
        fig_bar.update_traces(textposition='outside', textfont=dict(size=12, color=TAMARIND))
        
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # ============================================================
    # PAGE: PROFIL SEGMENT
    # ============================================================
    elif page == "📊 Profil Segment":
        st.markdown('<div class="section-header">📊 Profil & Karakteristik Segment</div>', unsafe_allow_html=True)
        
        # Display segment cards
        segment_colors = {
            "S0 - Loyal Hemat": CAMEL_COAT,
            "S1 - Loyal Premium": BOHO,
            "S2 - Baru Basic": RUBINE,
            "S3 - Berisiko Tinggi": TAMARIND
        }
        
        for idx, row in prof.iterrows():
            seg_name = row["nama_segmen"]
            color = segment_colors.get(seg_name, BOHO)
            
            with st.container():
                col_info, col_rec = st.columns([2, 1])
                
                with col_info:
                    st.markdown(f"""
                    <div class="segment-card" style="border-top-color: {color};">
                        <h3 style="color: {TAMARIND}; margin-bottom: 1rem;">🏷️ {seg_name}</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    
                    with col_m1:
                        st.metric("Jumlah Pelanggan", f"{int(row['jumlah']):,}", f"{row['pct_pelanggan']:.1f}% dari total")
                    with col_m2:
                        st.metric("Rata-rata Tenure", f"{row['avg_tenure']:.1f} bulan")
                    with col_m3:
                        st.metric("Rata-rata Monthly", f"${row['avg_monthly']:.2f}")
                    with col_m4:
                        st.metric("Churn Rate", f"{row['churn_rate']:.1f}%")
                    
                    col_m5, col_m6, col_m7, col_m8 = st.columns(4)
                    with col_m5:
                        st.metric("Layanan (avg)", f"{row['avg_services']:.1f}")
                    with col_m6:
                        st.metric("Kontrak (bulan)", f"{row['avg_contract']:.1f}")
                    with col_m7:
                        st.metric("% Fiber Optic", f"{row['pct_fiber']:.1f}%")
                    with col_m8:
                        st.metric("% Auto Pay", f"{row['pct_autopay']:.1f}%")
                
                with col_rec:
                    st.markdown(f"""
                    <div class="recommendation-box">
                        <strong style="color: {RUBINE};">💡 Rekomendasi:</strong><br>
                        <span style="color: {TAMARIND};">{row['rekomendasi']}</span>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
        
        # Detailed table
        st.markdown("### 📋 Tabel Profil Segment Lengkap")
        
        prof_display = prof[[
            'jumlah', 'avg_tenure', 'avg_monthly', 'avg_total',
            'avg_services', 'avg_contract', 'pct_fiber', 'pct_autopay',
            'pct_senior', 'pct_family', 'churn_rate', 'pct_pelanggan'
        ]].copy()
        
        prof_display.columns = [
            'Jumlah', 'Avg Tenure (bln)', 'Avg Monthly ($)', 'Avg Total ($)',
            'Avg Layanan', 'Avg Kontrak (bln)', '% Fiber', '% Auto Pay',
            '% Senior', '% Family', 'Churn Rate (%)', '% Pelanggan'
        ]
        
        st.dataframe(
            prof_display.style.background_gradient(cmap='RdYlBu_r', subset=['Churn Rate (%)'])
            .format({
                'Jumlah': '{:,.0f}',
                'Avg Tenure (bln)': '{:.1f}',
                'Avg Monthly ($)': '${:.2f}',
                'Avg Total ($)': '${:.2f}',
                'Avg Layanan': '{:.2f}',
                'Avg Kontrak (bln)': '{:.1f}',
                '% Fiber': '{:.1f}%',
                '% Auto Pay': '{:.1f}%',
                '% Senior': '{:.1f}%',
                '% Family': '{:.1f}%',
                'Churn Rate (%)': '{:.2f}%',
                '% Pelanggan': '{:.2f}%'
            }),
            use_container_width=True
        )
    
    # ============================================================
    # PAGE: PREDIKSI CHURN
    # ============================================================
    elif page == "🔮 Prediksi Churn":
        st.markdown('<div class="section-header">🔮 Model Prediksi Churn</div>', unsafe_allow_html=True)
        
        # Model Metrics
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        
        metrics_display = [
            ("Accuracy", metrics['accuracy'], "🎯"),
            ("Precision", metrics['precision'], "🎪"),
            ("Recall", metrics['recall'], "🔍"),
            ("F1-Score", metrics['f1'], "⚖️"),
            ("AUC-ROC", metrics['auc'], "📈")
        ]
        
        for col, (label, value, icon) in zip([col_m1, col_m2, col_m3, col_m4, col_m5], metrics_display):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{icon} {label}</div>
                    <div class="metric-value">{value*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
        
        # Risk Distribution
        st.markdown("### 🎯 Distribusi Risiko Churn")
        
        risk_dist = df["risk_tier"].value_counts()
        
        fig_risk = go.Figure(data=[go.Bar(
            x=risk_dist.index,
            y=risk_dist.values,
            marker_color=[CAMEL_COAT, BOHO, RUBINE],
            text=risk_dist.values,
            textposition='outside'
        )])
        
        fig_risk.update_layout(
            title="Distribusi Pelanggan berdasarkan Risiko Churn",
            xaxis_title="Tingkat Risiko",
            yaxis_title="Jumlah Pelanggan",
            paper_bgcolor=WHITE_SOFT,
            plot_bgcolor=CREAM_LIGHT,
            font=dict(family='Inter', size=12),
            height=400
        )
        
        st.plotly_chart(fig_risk, use_container_width=True)
        
        # Churn Probability Distribution
        col_prob1, col_prob2 = st.columns(2)
        
        with col_prob1:
            st.markdown("### 📊 Distribusi Probabilitas Churn")
            
            fig_hist = px.histogram(
                df, x="churn_proba", nbins=50,
                color="Churn",
                color_discrete_map={"Yes": RUBINE, "No": CAMEL_COAT},
                labels={"churn_proba": "Probabilitas Churn", "count": "Jumlah"},
                barmode='overlay',
                opacity=0.7
            )
            
            fig_hist.update_layout(
                paper_bgcolor=WHITE_SOFT,
                plot_bgcolor=CREAM_LIGHT,
                font=dict(family='Inter', size=12),
                height=400
            )
            
            st.plotly_chart(fig_hist, use_container_width=True)
        
        with col_prob2:
            st.markdown("### 🥧 Komposisi Churn vs Retain")
            
            churn_counts = df["Churn"].value_counts()
            
            fig_pie2 = go.Figure(data=[go.Pie(
                labels=['Retain (No)', 'Churn (Yes)'],
                values=churn_counts.values,
                hole=0.5,
                marker=dict(colors=[CAMEL_COAT, RUBINE]),
                textinfo='label+percent+value',
                textfont=dict(size=13, color=ITALIAN_ROAST)
            )])
            
            fig_pie2.update_layout(
                paper_bgcolor=WHITE_SOFT,
                font=dict(family='Inter', size=12),
                height=400
            )
            
            st.plotly_chart(fig_pie2, use_container_width=True)
        
        # Confusion Matrix
        st.markdown("### 🎯 Confusion Matrix")
        
        y_true = (df["Churn"] == "Yes").astype(int)
        y_pred = (df["churn_proba"] >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Predicted No', 'Predicted Yes'],
            y=['Actual No', 'Actual Yes'],
            colorscale=[[0, CAMEL_COAT], [1, RUBINE]],
            text=cm,
            texttemplate="%{text}",
            textfont=dict(size=20, color=ITALIAN_ROAST),
            hoverongaps=False
        ))
        
        fig_cm.update_layout(
            title="Confusion Matrix - Model Prediksi Churn",
            xaxis_title="Prediksi",
            yaxis_title="Aktual",
            paper_bgcolor=WHITE_SOFT,
            font=dict(family='Inter', size=12),
            height=400
        )
        
        st.plotly_chart(fig_cm, use_container_width=True)
    
    # ============================================================
    # PAGE: FEATURE IMPORTANCE
    # ============================================================
    elif page == "📈 Feature Importance":
        st.markdown('<div class="section-header">📈 Feature Importance - Model Churn Prediction</div>', unsafe_allow_html=True)
        
        col_fi1, col_fi2 = st.columns([1.5, 1])
        
        with col_fi1:
            st.markdown("### 🏆 Top 15 Fitur Paling Berpengaruh")
            
            top_imp = imp.head(15)
            
            fig_fi = px.bar(
                x=top_imp.values,
                y=top_imp.index,
                orientation='h',
                color=top_imp.values,
                color_continuous_scale=[CAMEL_COAT, BOHO, RUBINE, TAMARIND],
                labels={'x': 'Importance Score', 'y': 'Feature'},
                text=top_imp.values.round(4)
            )
            
            fig_fi.update_layout(
                paper_bgcolor=WHITE_SOFT,
                plot_bgcolor=CREAM_LIGHT,
                font=dict(family='Inter', size=11),
                coloraxis_showscale=False,
                height=500,
                yaxis=dict(autorange="reversed")
            )
            
            fig_fi.update_traces(textposition='outside', textfont=dict(size=10, color=TAMARIND))
            
            st.plotly_chart(fig_fi, use_container_width=True)
        
        with col_fi2:
            st.markdown("### 📊 Model Performance Summary")
            
            # Create a gauge chart for accuracy
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=metrics['accuracy'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Model Accuracy", 'font': {'size': 16, 'color': TAMARIND}},
                delta={'reference': 80},
                number={'suffix': "%"},
                gauge={
                    'axis': {'range': [None, 100], 'tickcolor': TAMARIND},
                    'bar': {'color': RUBINE},
                    'bgcolor': CREAM_LIGHT,
                    'borderwidth': 2,
                    'bordercolor': BOHO,
                    'steps': [
                        {'range': [0, 60], 'color': CAMEL_COAT},
                        {'range': [60, 80], 'color': BOHO},
                        {'range': [80, 100], 'color': RUBINE}
                    ],
                    'threshold': {
                        'line': {'color': TAMARIND, 'width': 4},
                        'thickness': 0.75,
                        'value': 85
                    }
                }
            ))
            
            fig_gauge.update_layout(
                paper_bgcolor=WHITE_SOFT,
                font=dict(family='Inter', size=12),
                height=300
            )
            
            st.plotly_chart(fig_gauge, use_container_width=True)
            
            # Key insights
            st.markdown("### 💡 Key Insights")
            
            insights = [
                f"✅ Model mencapai **accuracy {metrics['accuracy']*100:.1f}%** dalam memprediksi churn",
                f"✅ **AUC-ROC {metrics['auc']*100:.1f}%** menunjukkan kemampuan diskriminasi yang baik",
                f"✅ **Recall {metrics['recall']*100:.1f}%** berarti model berhasil mengidentifikasi {metrics['recall']*100:.0f}% pelanggan yang benar-benar churn",
                f"⚠️ **Precision {metrics['precision']*100:.1f}%** menunjukkan ada beberapa false positive yang perlu diperhatikan"
            ]
            
            for insight in insights:
                st.markdown(f"""
                <div class="recommendation-box">
                    {insight}
                </div>
                """, unsafe_allow_html=True)
        
        # Feature importance table
        st.markdown("### 📋 Detail Feature Importance")
        
        imp_df = imp.reset_index()
        imp_df.columns = ['Feature', 'Importance']
        imp_df['Percentage'] = (imp_df['Importance'] / imp_df['Importance'].sum() * 100).round(2)
        imp_df['Cumulative %'] = imp_df['Percentage'].cumsum().round(2)
        
        st.dataframe(
            imp_df.head(20).style.background_gradient(cmap='RdYlBu_r', subset=['Importance'])
            .format({'Importance': '{:.4f}', 'Percentage': '{:.2f}%', 'Cumulative %': '{:.2f}%'}),
            use_container_width=True
        )
    
    # ============================================================
    # FOOTER
    # ============================================================
    st.markdown("---")
    st.markdown(f"""
    <div style="text-align: center; padding: 2rem; background: linear-gradient(135deg, {ITALIAN_ROAST}, {TAMARIND}); border-radius: 12px; color: {CAMEL_COAT};">
        <h4 style="font-family: 'Playfair Display', serif; margin-bottom: 0.5rem;">Customer Segmentation Dashboard</h4>
        <p style="font-size: 0.9rem; margin: 0; opacity: 0.8;">
            Built with ❤️ by <strong>Shafadel Lestariyan Liany</strong> | Powered by Streamlit & Python
        </p>
        <p style="font-size: 0.75rem; margin-top: 0.5rem; opacity: 0.6;">
            © 2026 - All Rights Reserved
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
