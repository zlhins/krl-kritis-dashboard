"""
Sistem Intelijen KRL Jabodetabek — Prediksi Titik Kritis Jaringan
Node2Vec + LightGBM | Framework KDD
Versi Final — Ultra-Optimized, Tanpa Redundansi, Multi-User Safe.
"""

import os
import uuid
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from pyvis.network import Network

# =============================================================================
# 1. KONFIGURASI TAMPILAN
# =============================================================================
st.set_page_config(page_title="Prediksi Titik Kritis KRL", page_icon="🚆", layout="wide")

PRIMARY = "#0F172A"
ACCENT = "#E11D48"
MUTED = "#64748B"
BORDER = "#E2E8F0"
CARD_BG = "#FFFFFF"
PAGE_BG = "#F8FAFC"
GOOD = "#16A34A"
WARN = "#F59E0B"

KATEGORI_COLOR = {
    "Sangat Kritis": "#881337",
    "Kritis": ACCENT,
    "Cukup Kritis": WARN,
    "Relatif Aman": "#94A3B8",
}

st.markdown(f"""
<style>
    .stApp {{ background-color: {PAGE_BG}; font-family: 'Inter', sans-serif; }}
    #MainMenu, footer {{ visibility: hidden; }}
    .dash-header {{ border-bottom: 2px solid {PRIMARY}; padding-bottom: 12px; margin-bottom: 20px; }}
    .dash-header h1 {{ color: {PRIMARY}; margin: 0; font-size: 24px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; line-height: 1.2; }}
    .dash-header p {{ color: {MUTED}; margin: 4px 0 0 0; font-size: 13.5px; }}
    .kpi-card {{ background: {CARD_BG}; border: 1px solid {BORDER}; border-top: 3px solid {ACCENT}; padding: 14px 18px; border-radius: 6px; box-shadow: 0 1px 3px rgba(0,0,0,0.03); height: 100%; }}
    .kpi-label {{ font-size: 11.5px; color: {MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }}
    .kpi-value {{ font-size: 22px; color: {PRIMARY}; font-weight: 700; margin-top: 6px; line-height: 1.25; }}
    .kpi-sub {{ font-size: 12px; color: {MUTED}; font-weight: 400; }}
    .note-box {{ background: #FFF7ED; border-left: 3px solid {WARN}; padding: 10px 14px; border-radius: 4px; font-size: 13px; color: #7C2D12; margin-bottom: 14px; }}
    .info-box {{ background: #EFF6FF; border-left: 3px solid #3B82F6; padding: 10px 14px; border-radius: 4px; font-size: 13px; color: #1E3A8A; margin-bottom: 14px; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: 20px; border-bottom: 1px solid {BORDER}; flex-wrap: wrap; }}
    .stTabs [data-baseweb="tab"] {{ background-color: transparent; border: none; padding: 10px 4px; color: {MUTED}; font-weight: 600; font-size: 13.5px; }}
    .stTabs [aria-selected="true"] {{ color: {ACCENT} !important; border-bottom: 2px solid {ACCENT} !important; }}
    .station-pill {{ display:inline-block; padding: 2px 10px; border-radius: 12px; font-size: 12px; font-weight: 600; color: white; }}
</style>
""", unsafe_allow_html=True)

LINE_COLORS = {
    "COMMUTER LINE BOGOR": "#E30A16",
    "COMMUTER LINE CIKARANG": "#0084D8",
    "COMMUTER LINE RANGKASBITUNG": "#16812B",
    "COMMUTER LINE TANGERANG": "#623814",
    "COMMUTER LINE BST": "#262262",
    "COMMUTER LINE TANJUNGPRIUK": "#DD0067",
    "COMMUTERLINE MERAK": "#16812B",
}

def base_line(line_name: str) -> str:
    ln = line_name.replace(" (TIDAK ANGKUT PENUMPANG)", "").strip()
    if ln.startswith("DINAS"):
        return "DINASAN / LANGSIR"
    return ln

# =============================================================================
# 2. DATA STATIS TERVERIFIKASI (Dari naskah skripsi Bab 4-8)
# =============================================================================
NETWORK_STATS = {
    "n_nodes": 94, "n_edges": 421, "n_jadwal_bersih": 18297,
    "density": 0.0482, "weakly_connected": True, "n_scc": 76,
    "avg_in_degree": 4.48, "avg_out_degree": 4.48,
    "max_in_degree": 52, "max_out_degree": 11, "n_isolated": 0,
}

MODEL_METRICS = {
    "mae": 0.3152, "rmse": 0.8903, "spearman": 0.7802, "spearman_p": 0.0000,
    "kendall_tau": 0.6101,
}

ABLATION = pd.DataFrame([
    {"Konfigurasi": "Topologi Saja (Baseline)", "Jumlah Fitur": 6, "MAE": 0.2868, "RMSE": 0.7938, "Spearman": 0.8281},
    {"Konfigurasi": "Node2Vec Saja", "Jumlah Fitur": 32, "MAE": 0.5983, "RMSE": 1.4548, "Spearman": 0.4153},
    {"Konfigurasi": "Topologi + Node2Vec (Full — model penelitian)", "Jumlah Fitur": 38, "MAE": 0.3152, "RMSE": 0.8903, "Spearman": 0.7802},
])

FEAT_GAIN = pd.DataFrame([
    ("betweenness", "Topologi", 3377.5091, 131), ("closeness", "Topologi", 2531.6242, 136),
    ("out_degree", "Topologi", 814.2117, 199), ("in_degree", "Topologi", 770.9089, 141),
    ("in_degree_weighted", "Topologi", 550.8868, 64), ("out_degree_weighted", "Topologi", 451.6682, 224),
    ("n2v_9", "Node2Vec", 68.6378, 5), ("n2v_10", "Node2Vec", 62.2286, 21),
    ("n2v_3", "Node2Vec", 29.8274, 20), ("n2v_13", "Node2Vec", 28.1739, 29),
    ("n2v_30", "Node2Vec", 27.0, 34), ("n2v_21", "Node2Vec", 25.0, 52),
    ("n2v_22", "Node2Vec", 22.0, 38), ("n2v_29", "Node2Vec", 18.0, 23),
    ("n2v_20", "Node2Vec", 15.0, 27),
], columns=["Fitur", "Kelompok", "Gain", "Split"])

GAIN_GROUP_SHARE = {"Topologi": 95.9, "Node2Vec": 4.1}
SHAP_GROUP_SHARE = {"Topologi": 89.6, "Node2Vec": 10.4}

SHAP_TOP10 = pd.DataFrame([
    ("betweenness", "Topologi", 0.2323), ("closeness", "Topologi", 0.2122),
    ("in_degree", "Topologi", 0.1733), ("out_degree", "Topologi", 0.1027),
    ("in_degree_weighted", "Topologi", 0.0753), ("out_degree_weighted", "Topologi", 0.0746),
    ("n2v_21", "Node2Vec", 0.0134), ("n2v_22", "Node2Vec", 0.0100),
    ("n2v_30", "Node2Vec", 0.0098), ("n2v_10", "Node2Vec", 0.0092),
], columns=["Fitur", "Kelompok", "Mean |SHAP|"])

ARTICULATION_POINTS = pd.DataFrame([
    {"Station ID": "THB", "Nama Stasiun": "TANAH ABANG", "Impact Score (%)": 8.8864, "Betweenness": 0.0942, "In-Degree Weighted": 1290, "Ranking Aktual": 1},
    {"Station ID": "RK", "Nama Stasiun": "RANGKASBITUNG", "Impact Score (%)": 4.0927, "Betweenness": 0.0295, "In-Degree Weighted": 1100, "Ranking Aktual": 2},
])

N2V_PARAMS = {"dimensions": 32, "walk_length": 10, "num_walks": 50, "p": 1.0, "q": 1.0, "spearman_embedding_only": 0.6127}
LGB_PARAMS = {"subsample": 0.9, "reg_lambda": 0.05, "reg_alpha": 0.1, "n_estimators": 300, "min_child_samples": 5, "max_depth": 4, "learning_rate": 0.01, "colsample_bytree": 0.6}

SCOPE_NOTE = (
    "Output ini adalah tabel analitik berbasis data jadwal operasional historis. "
    "Sesuai batasan masalah skripsi, penelitian ini **tidak** mencakup rekomendasi kebijakan "
    "teknis, simulasi real-time, atau integrasi dengan sistem operasional KAI Commuter."
)

# =============================================================================
# 3. MESIN PEMROSES DATA
# =============================================================================
@st.cache_data(show_spinner="Memuat & memproses data operasional...")
def load_and_process_data():
    df_stasiun = pd.read_csv("data/snapshot_stasiun_valid.csv")
    df_jadwal = pd.read_csv("data/snapshot_jadwal_final_preprocessing.csv")
    df_prediksi = pd.read_csv("data/hasil_prediksi_94_stasiun.csv")

    df_jadwal["departs_at"] = pd.to_datetime(df_jadwal["departs_at"])
    df_jadwal["arrives_at"] = pd.to_datetime(df_jadwal["arrives_at"])
    df_jadwal["travel_time_mins"] = (df_jadwal["arrives_at"] - df_jadwal["departs_at"]).dt.total_seconds() / 60.0
    df_jadwal = df_jadwal[df_jadwal["travel_time_mins"] > 0].copy()
    df_jadwal["lintas"] = df_jadwal["line"].apply(base_line)
    df_jadwal["is_revenue"] = ~df_jadwal["line"].str.contains("TIDAK ANGKUT PENUMPANG|DINAS", regex=True)

    df_rute = (
        df_jadwal.groupby(["station_origin_id", "station_destination_id", "lintas"])
        .agg(frekuensi_kereta=("train_id", "count"), avg_travel_time=("travel_time_mins", "mean"))
        .reset_index()
    )
    df_rute_dominan = (
        df_rute.sort_values("frekuensi_kereta", ascending=False)
        .drop_duplicates(subset=["station_origin_id", "station_destination_id"])
    )

    df_master = pd.merge(
        df_stasiun[["id", "name", "daop"]], df_prediksi,
        left_on="id", right_on="Station ID", how="inner"
    )
    df_master["is_articulation"] = df_master["id"].isin(ARTICULATION_POINTS["Station ID"])

    lines_per_station = (
        pd.concat([
            df_jadwal[["station_origin_id", "lintas"]].rename(columns={"station_origin_id": "id"}),
            df_jadwal[["station_destination_id", "lintas"]].rename(columns={"station_destination_id": "id"}),
        ]).groupby("id")["lintas"].nunique().rename("jumlah_lintas")
    )
    df_master = df_master.merge(lines_per_station, on="id", how="left")
    df_master["jumlah_lintas"] = df_master["jumlah_lintas"].fillna(0).astype(int)

    return df_master, df_rute_dominan, df_prediksi, df_jadwal

try:
    df_master, df_rute, df_prediksi, df_jadwal = load_and_process_data()
except Exception as e:
    st.error(f"Gagal memuat data dari folder 'data/'. Detail: {e}")
    st.stop()

# =============================================================================
# 4. SIDEBAR — FILTER GLOBAL
# =============================================================================
with st.sidebar:
    st.markdown("### 🔎 Filter & Pencarian")
    kategori_pilihan = st.multiselect(
        "Kategori kekritisan",
        options=["Sangat Kritis", "Kritis", "Cukup Kritis", "Relatif Aman"],
        default=["Sangat Kritis", "Kritis", "Cukup Kritis", "Relatif Aman"],
    )
    lintas_pilihan = st.multiselect(
        "Lintas KRL",
        options=sorted([l for l in df_jadwal["lintas"].unique() if l != "DINASAN / LANGSIR"]),
        default=[],
        help="Kosongkan untuk menampilkan semua lintas. Memengaruhi tab Topologi Graf.",
    )
    show_dinas = st.checkbox("Sertakan perjalanan dinas/langsir", value=False)
    st.markdown("---")
    cari_stasiun = st.selectbox(
        "Cari stasiun tertentu",
        options=["(tidak ada)"] + sorted(df_master["Nama Stasiun"].tolist()),
    )
    st.markdown("---")
    st.caption(
        "⚠️ Peta geospasial dihapus dari versi ini karena file sumber "
        "(`snapshot_stasiun_valid.csv`) tidak memuat koordinat latitude/longitude. "
        "Menampilkan peta dengan koordinat default akan menumpuk semua stasiun di satu titik yang menyesatkan."
    )

df_view = df_master[df_master["Kategori"].isin(kategori_pilihan)]

# =============================================================================
# 5. HEADER & KPI
# =============================================================================
st.markdown("""
<div class="dash-header">
    <h1>🚆 Sistem Prediksi Titik Kritis KRL Jabodetabek</h1>
    <p>Knowledge Discovery in Databases (KDD) · Node2Vec Embedding + LightGBM Regressor · 5-Fold Cross-Validation</p>
</div>
""", unsafe_allow_html=True)

total_stasiun = len(df_master)
n_sangat_kritis = (df_master["Kategori"] == "Sangat Kritis").sum()
n_kritis = (df_master["Kategori"] == "Kritis").sum()
top_stasiun = df_master.sort_values("Ranking Prediksi").iloc[0]
avg_time = df_jadwal["travel_time_mins"].mean()

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(f'<div class="kpi-card"><div class="kpi-label">Stasiun dalam Jaringan</div><div class="kpi-value">{total_stasiun}</div><div class="kpi-sub">{NETWORK_STATS["n_edges"]} relasi langsung (edge)</div></div>', unsafe_allow_html=True)
k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Rata-rata Waktu Tempuh</div><div class="kpi-value">{avg_time:.1f} mnt</div><div class="kpi-sub">antar stasiun bertetangga</div></div>', unsafe_allow_html=True)
k3.markdown(f'<div class="kpi-card"><div class="kpi-label">Prioritas Kritis</div><div class="kpi-value" style="color:{ACCENT};">{n_sangat_kritis + n_kritis} Stasiun</div><div class="kpi-sub">{n_sangat_kritis} Sangat Kritis · {n_kritis} Kritis</div></div>', unsafe_allow_html=True)
k4.markdown(f'<div class="kpi-card"><div class="kpi-label">Paling Rawan (Rank 1)</div><div class="kpi-value" style="font-size:17px;">{top_stasiun["Nama Stasiun"]}</div><div class="kpi-sub">Prediksi CV: {top_stasiun["Prediksi CV (%)"]:.2f}%</div></div>', unsafe_allow_html=True)
k5.markdown(f'<div class="kpi-card"><div class="kpi-label">Akurasi Model (Spearman ρ)</div><div class="kpi-value" style="color:{GOOD};">{MODEL_METRICS["spearman"]:.4f}</div><div class="kpi-sub">p &lt; 0.001 · signifikan</div></div>', unsafe_allow_html=True)

if cari_stasiun != "(tidak ada)":
    row = df_master[df_master["Nama Stasiun"] == cari_stasiun].iloc[0]
    warna = KATEGORI_COLOR[row["Kategori"]]
    art_txt = " · **Articulation Point** (penghapusannya memutus jaringan)" if row["is_articulation"] else ""
    st.markdown(
        f'<div class="info-box">📍 <b>{row["Nama Stasiun"]}</b> ({row["id"]}) — '
        f'<span class="station-pill" style="background:{warna};">{row["Kategori"]}</span> · '
        f'Ranking prediksi #{int(row["Ranking Prediksi"])} dari {total_stasiun} · '
        f'Prediksi CV {row["Prediksi CV (%)"]:.2f}% (aktual {row["Impact Aktual (%)"]:.2f}%) · '
        f'Terhubung {int(row["jumlah_lintas"])} lintas{art_txt}</div>',
        unsafe_allow_html=True,
    )

st.write("")

# =============================================================================
# 6. TAB NAVIGASI
# =============================================================================
tab0, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Ringkasan", "🕸️ Topologi Graf", "🎯 Evaluasi Model", 
    "🧠 XAI & Feature Importance", "🔬 Ablation Study", "🔗 Titik Artikulasi", "📋 Data Tabular"
])

# ----------------- TAB 0: RINGKASAN -----------------
with tab0:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown("#### Distribusi Kategori Kekritisan (94 Stasiun)")
        cat_counts = df_master["Kategori"].value_counts().reindex(["Sangat Kritis", "Kritis", "Cukup Kritis", "Relatif Aman"])
        fig = go.Figure(go.Bar(
            x=cat_counts.index, y=cat_counts.values, marker_color=[KATEGORI_COLOR[c] for c in cat_counts.index],
            text=cat_counts.values, textposition="outside",
        ))
        fig.update_layout(template="plotly_white", height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Jumlah Stasiun")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("#### Struktur Jaringan")
        st.markdown(f"""
- **Node (stasiun):** {NETWORK_STATS['n_nodes']}
- **Edge (relasi langsung):** {NETWORK_STATS['n_edges']}
- **Jadwal bersih diproses:** {NETWORK_STATS['n_jadwal_bersih']:,} baris
- **Densitas graf:** {NETWORK_STATS['density']} (jarang/*sparse*, wajar untuk jaringan transit)
- **Weakly connected:** {'Ya' if NETWORK_STATS['weakly_connected'] else 'Tidak'} — jaringan operasional terhubung penuh
- **Rata-rata in/out-degree:** {NETWORK_STATS['avg_in_degree']} / {NETWORK_STATS['avg_out_degree']}
- **Articulation points:** 2 stasiun (lihat tab Titik Artikulasi)
""")

    st.markdown("#### Top 10 Stasiun Paling Kritis (berdasarkan Prediksi CV — evaluasi jujur, out-of-fold)")
    top10 = df_master.sort_values("Ranking Prediksi").head(10)[
        ["Ranking Prediksi", "Nama Stasiun", "id", "Kategori", "Prediksi CV (%)", "Impact Aktual (%)", "Selisih Rank", "jumlah_lintas"]
    ].rename(columns={"id": "Station ID", "jumlah_lintas": "Jml. Lintas"})
    st.dataframe(top10, use_container_width=True, hide_index=True)
    st.markdown(f'<div class="note-box">📌 <b>Catatan cakupan penelitian:</b> {SCOPE_NOTE}</div>', unsafe_allow_html=True)

# ----------------- TAB 1: GRAF INTERAKTIF -----------------
with tab1:
    st.markdown("### Representasi Graf Operasional KRL (dipelajari Node2Vec)")
    st.caption("Ukuran & warna merah node = tingkat kekritisan. Warna edge = lintas KRL resmi.")

    df_rute_plot = df_rute.copy()
    if lintas_pilihan:
        df_rute_plot = df_rute_plot[df_rute_plot["lintas"].isin(lintas_pilihan)]
    if not show_dinas:
        df_rute_plot = df_rute_plot[df_rute_plot["lintas"] != "DINASAN / LANGSIR"]

    node_ids_in_view = set(df_rute_plot["station_origin_id"]) | set(df_rute_plot["station_destination_id"])
    df_nodes_plot = df_master[df_master["id"].isin(node_ids_in_view)] if (lintas_pilihan or not show_dinas) else df_master

    with st.spinner("Merender graf fisika..."):
        net = Network(height="520px", width="100%", bgcolor=PAGE_BG, font_color=PRIMARY, directed=True)
        net.force_atlas_2based(gravity=-60, central_gravity=0.008, spring_length=110)

        for _, row in df_nodes_plot.iterrows():
            warna = KATEGORI_COLOR[row["Kategori"]]
            ukuran = 26 if row["Kategori"] == "Sangat Kritis" else (20 if row["Kategori"] == "Kritis" else (13 if row["Kategori"] == "Cukup Kritis" else 9))
            judul_hover = (
                f"{row['Nama Stasiun']} ({row['id']})\nKategori: {row['Kategori']}\n"
                f"Prediksi CV: {row['Prediksi CV (%)']:.2f}%  |  Ranking: #{int(row['Ranking Prediksi'])}\n"
                f"Jumlah lintas: {int(row['jumlah_lintas'])}{str(chr(10)+'Articulation Point' if row['is_articulation'] else '')}"
            )
            net.add_node(row["id"], label=row["Nama Stasiun"], title=judul_hover, color=warna, size=ukuran, borderWidth=3 if row["is_articulation"] else 1)

        for _, row in df_rute_plot.iterrows():
            if row["station_origin_id"] in node_ids_in_view and row["station_destination_id"] in node_ids_in_view:
                warna_edge = LINE_COLORS.get(row["lintas"], "#94A3B8")
                net.add_edge(row["station_origin_id"], row["station_destination_id"], color=warna_edge, title=f"{row['lintas']} · {int(row['frekuensi_kereta'])}x", width=1 + min(row["frekuensi_kereta"] / 20, 3))

        # Mengamankan file render untuk multi-user environment
        temp_html_name = f"krl_network_{uuid.uuid4().hex[:8]}.html"
        net.save_graph(temp_html_name)
        with open(temp_html_name, "r", encoding="utf-8") as f:
            components.html(f.read(), height=540)
        os.remove(temp_html_name) # Langsung dihapus agar tidak menuhin memori disk cloud

    legend_html = " &nbsp;&nbsp; ".join(f'<span style="color:{c};">●</span> {name.replace("COMMUTER LINE ", "").replace("COMMUTERLINE ", "").title()}' for name, c in LINE_COLORS.items())
    st.markdown(f"**Legenda lintas:** {legend_html}", unsafe_allow_html=True)
    st.caption(f"Menampilkan {len(df_nodes_plot)} stasiun dan {len(df_rute_plot)} edge sesuai filter aktif.")

# ----------------- TAB 2: EVALUASI MODEL -----------------
with tab2:
    st.markdown("### Metrik Evaluasi Model (5-Fold Cross-Validation, prediksi out-of-fold)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Spearman Rank (ρ)", f"{MODEL_METRICS['spearman']:.4f}", "78.0% konsistensi ranking")
    m2.metric("Kendall Tau (τ)", f"{MODEL_METRICS['kendall_tau']:.4f}", "validasi tambahan")
    m3.metric("MAE", f"{MODEL_METRICS['mae']:.4f} pp", "poin persentase", delta_color="off")
    m4.metric("RMSE", f"{MODEL_METRICS['rmse']:.4f} pp", "poin persentase", delta_color="off")

    st.markdown('<div class="info-box">Metrik primer penelitian ini adalah <b>Spearman ρ</b>, karena tujuannya adalah menghasilkan <i>ranking</i> prioritas stasiun kritis — bukan memprediksi nilai impact score secara presisi. RMSE &gt; MAE menunjukkan ada sejumlah kecil prediksi dengan error besar (wajar pada dataset kecil dengan outlier seperti Manggarai).</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Prediksi CV vs Impact Aktual (94 stasiun)**")
        max_val = max(df_prediksi["Impact Aktual (%)"].max(), df_prediksi["Prediksi CV (%)"].max()) * 1.05
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines", line=dict(color="gray", width=1, dash="dash"), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=df_prediksi["Impact Aktual (%)"], y=df_prediksi["Prediksi CV (%)"], mode="markers", marker=dict(color=ACCENT, size=8, opacity=0.7, line=dict(width=0.5, color="white")), text=df_prediksi["Nama Stasiun"], hovertemplate="%{text}<br>Aktual: %{x:.2f}%<br>Prediksi CV: %{y:.2f}%<extra></extra>"))
        fig.update_layout(template="plotly_white", height=380, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Impact Aktual (%)", yaxis_title="Prediksi CV (%)", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.markdown("**Distribusi Akurasi Ranking (94 stasiun)**")
        N = len(df_prediksi)
        th_hampir, th_cukup = int(N * 0.05), int(N * 0.15)

        def acc_cat(v):
            if v == 0: return "Tepat"
            elif v <= th_hampir: return "Hampir Tepat"
            elif v <= th_cukup: return "Cukup"
            return "Perlu Perbaikan"

        acc = df_prediksi["Selisih Rank"].apply(acc_cat).value_counts().reindex(["Tepat", "Hampir Tepat", "Cukup", "Perlu Perbaikan"])
        fig2 = go.Figure(go.Bar(x=acc.values, y=acc.index, orientation="h", marker_color=[GOOD, "#84CC16", WARN, ACCENT], text=[f"{v} ({v/N*100:.1f}%)" for v in acc.values], textposition="outside"))
        fig2.update_layout(template="plotly_white", height=380, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Jumlah Stasiun")
        st.plotly_chart(fig2, use_container_width=True)
        st.caption(f"Rata-rata selisih ranking: {df_prediksi['Selisih Rank'].mean():.2f} posisi. Kesalahan ranking terkonsentrasi pada stasiun non-kritis dengan impact score yang sangat mirip.")

    with st.expander("ℹ️ Catatan tentang outlier Manggarai"):
        st.markdown("Manggarai memiliki impact score aktual 9.60% — 11× di atas rata-rata. Saat Manggarai berada di fold uji, model dilatih **tanpa** melihat nilai ekstremnya, sehingga prediksinya under-estimate (3.47%). Ini **bukan kegagalan model**, melainkan konsekuensi wajar dari evaluasi out-of-fold yang jujur.")
    with st.expander("🔧 Parameter model yang digunakan"):
        col_p1, col_p2 = st.columns(2)
        col_p1.markdown("**Node2Vec**"); col_p1.json(N2V_PARAMS)
        col_p2.markdown("**LightGBM**"); col_p2.json(LGB_PARAMS)

# ----------------- TAB 3: XAI -----------------
with tab3:
    st.markdown("### Analisis Feature Importance (Gain + Split) — Top 15")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Gain Importance**")
        d = FEAT_GAIN.sort_values("Gain")
        fig = go.Figure(go.Bar(x=d["Gain"], y=d["Fitur"], orientation="h", marker_color=[("#3498db" if k == "Node2Vec" else "#e74c3c") for k in d["Kelompok"]], hovertemplate="%{y}<br>Gain: %{x}<extra></extra>"))
        fig.update_layout(template="plotly_white", height=380, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("**Split Importance**")
        d2 = FEAT_GAIN.sort_values("Split")
        fig2 = go.Figure(go.Bar(x=d2["Split"], y=d2["Fitur"], orientation="h", marker_color=[("#3498db" if k == "Node2Vec" else "#e74c3c") for k in d2["Kelompok"]], hovertemplate="%{y}<br>Split: %{x}<extra></extra>"))
        fig2.update_layout(template="plotly_white", height=380, margin=dict(l=0, r=0, t=0, b=0))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('<div style="display:flex; gap:20px; justify-content:center; margin: 4px 0 20px;"><div style="display:flex; align-items:center; gap:6px;"><div style="width:12px;height:12px;background:#e74c3c;border-radius:3px;"></div><span style="font-size:13px;color:#64748B;">Topologi</span></div><div style="display:flex; align-items:center; gap:6px;"><div style="width:12px;height:12px;background:#3498db;border-radius:3px;"></div><span style="font-size:13px;color:#64748B;">Node2Vec</span></div></div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns([1, 1, 1.2])
    with c1:
        st.markdown("**Kontribusi Gain per Kelompok**")
        fig3 = go.Figure(go.Pie(labels=list(GAIN_GROUP_SHARE.keys()), values=list(GAIN_GROUP_SHARE.values()), marker=dict(colors=["#e74c3c", "#3498db"], line=dict(color="white", width=2)), textinfo="percent"))
        fig3.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=260, showlegend=True, legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig3, use_container_width=True)
    with c2:
        st.markdown("**Kontribusi SHAP per Kelompok**")
        fig4 = go.Figure(go.Pie(labels=list(SHAP_GROUP_SHARE.keys()), values=list(SHAP_GROUP_SHARE.values()), marker=dict(colors=["#e74c3c", "#3498db"], line=dict(color="white", width=2)), textinfo="percent"))
        fig4.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=260, showlegend=True, legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig4, use_container_width=True)
    with c3:
        st.markdown("**Top 10 Fitur — Mean |SHAP|**")
        st.dataframe(SHAP_TOP10, use_container_width=True, hide_index=True, height=260)

    st.markdown('<div class="info-box">📌 <b>Interpretasi:</b> Node2Vec menyumbang hanya 4.1% total Gain (89.6% SHAP untuk topologi), namun tetap dipertahankan karena: (a) 32 dimensi embedding saling berkorelasi sehingga gain terdistribusi tipis; (b) fitur topologi secara langsung mengukur hal yang mirip dengan impact score sehingga wajar mendominasi; dan (c) Node2Vec menangkap pola struktural kontekstual.</div>', unsafe_allow_html=True)

# ----------------- TAB 4: ABLATION STUDY -----------------
with tab4:
    st.markdown("### Ablation Study — Apakah Node2Vec Benar-Benar Diperlukan?")
    st.caption("Tiga konfigurasi fitur dibandingkan dengan parameter LightGBM yang identik (5-Fold CV).")
    st.dataframe(ABLATION, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    for col, metric, better in zip([c1, c2, c3], ["MAE", "RMSE", "Spearman"], ["lower", "lower", "higher"]):
        vals = ABLATION[metric].values
        best_idx = int(np.argmin(vals)) if better == "lower" else int(np.argmax(vals))
        colors = ["#2ecc71" if i == best_idx else "#bdc3c7" for i in range(3)]
        fig = go.Figure(go.Bar(x=["Topologi\nSaja", "Node2Vec\nSaja", "Topologi +\nNode2Vec"], y=vals, marker_color=colors, text=[f"{v:.4f}" for v in vals], textposition="outside"))
        fig.update_layout(template="plotly_white", height=300, margin=dict(l=0, r=0, t=30, b=0), title=dict(text=f"{metric} ({'↓ lebih baik' if better=='lower' else '↑ lebih baik'})", font=dict(size=13)))
        col.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="note-box">📌 <b>Temuan utama:</b><br>• Selisih Spearman antara Baseline dan Full model hanya 0.0479 — <b>tidak signifikan secara praktis</b>.<br>• Node2Vec saja jauh lebih buruk (Spearman 0.4153) — membuktikan fitur topologi adalah fondasi yang tidak tergantikan.<br>• Model Full (Topologi + Node2Vec) tetap dipilih karena konsisten dengan desain penelitian dan berpotensi lebih bermanfaat pada jaringan skala besar.</div>', unsafe_allow_html=True)

# ----------------- TAB 5: TITIK ARTIKULASI -----------------
with tab5:
    st.markdown("### Analisis Titik Artikulasi (Articulation Points)")
    st.caption("Stasiun yang jika dihapus akan memutus jaringan menjadi komponen terpisah.")
    st.markdown(f"**Total articulation points ditemukan: {len(ARTICULATION_POINTS)} dari {total_stasiun} stasiun**")
    st.dataframe(ARTICULATION_POINTS, use_container_width=True, hide_index=True)

    st.markdown("#### Top 5 Stasiun Kritis yang BUKAN Articulation Point")
    non_art_top5 = df_master[~df_master["is_articulation"]].sort_values("Ranking Aktual").head(5)[["id", "Nama Stasiun", "Impact Aktual (%)", "Ranking Aktual", "Kategori"]].rename(columns={"id": "Station ID"})
    st.dataframe(non_art_top5, use_container_width=True, hide_index=True)

    st.markdown('<div class="info-box">📌 Stasiun yang sekaligus articulation point <b>dan</b> memiliki impact score tinggi (Tanah Abang, Rangkasbitung) mengalami kerentanan ganda. Sementara stasiun seperti Manggarai kritis secara operasional walau jaringan tetap terhubung saat ia dihapus.</div>', unsafe_allow_html=True)

# ----------------- TAB 6: DATA TABULAR -----------------
with tab6:
    st.markdown("### Tabel Prioritas 94 Stasiun (Prediksi CV — Final Skripsi)")
    c1, c2 = st.columns([2, 1])
    with c1: cari_tabel = st.text_input("Cari nama/ID stasiun di tabel", "")
    with c2: urut_by = st.selectbox("Urutkan berdasarkan", ["Ranking Prediksi", "Ranking Aktual", "Selisih Rank", "Nama Stasiun"])

    df_tabel = df_master.drop(columns=["Station ID"]).rename(columns={"id": "Station ID"})
    df_tabel = df_tabel[df_tabel["Kategori"].isin(kategori_pilihan)]
    if cari_tabel:
        mask = (df_tabel["Nama Stasiun"].str.contains(cari_tabel, case=False) | df_tabel["Station ID"].str.contains(cari_tabel, case=False))
        df_tabel = df_tabel[mask]
    df_tabel = df_tabel.sort_values(urut_by)

    cols_show = ["Station ID", "Nama Stasiun", "Kategori", "Impact Aktual (%)", "Prediksi CV (%)", "Ranking Aktual", "Ranking Prediksi", "Selisih Rank", "jumlah_lintas", "is_articulation"]
    st.dataframe(df_tabel[cols_show].rename(columns={"jumlah_lintas": "Jml. Lintas", "is_articulation": "Articulation Point"}), use_container_width=True, hide_index=True, height=460)
    st.caption(f"Menampilkan {len(df_tabel)} dari {total_stasiun} stasiun.")

    st.download_button("⬇️ Unduh data terfilter (CSV)", data=df_tabel[cols_show].to_csv(index=False).encode("utf-8"), file_name="prediksi_titik_kritis_krl_terfilter.csv", mime="text/csv")