"""Streamlit frontend for TMDB movie success project.

Cinematic dark theme with gold accents — designed to feel like a
premium analytics dashboard, not a default Streamlit page.
"""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from tmdb_success.app_logic import build_single_prediction_frame
from tmdb_success.artifacts import ModelBundle, load_bundle
from tmdb_success.clustering import run_clustering_analysis
from tmdb_success.config import get_artifact_dir, get_dataset_path
from tmdb_success.data import load_dataset
from tmdb_success.eda import build_eda_summary
from tmdb_success.modeling import build_temporal_labeled_frames

# ---------------------------------------------------------------------------
# Theme constants
# ---------------------------------------------------------------------------
BG_DARK = "#0d1117"
BG_CARD = "#161b22"
BG_CARD_HOVER = "#1c2333"
ACCENT_GOLD = "#e8b931"
ACCENT_GOLD_DIM = "#c9981f"
TEXT_PRIMARY = "#e6edf3"
TEXT_SECONDARY = "#8b949e"
TEXT_MUTED = "#6e7681"
BORDER_SUBTLE = "#30363d"
SUCCESS_GREEN = "#3fb950"
DANGER_RED = "#f85149"

PLOTLY_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=TEXT_PRIMARY, size=13),
        xaxis=dict(
            gridcolor=BORDER_SUBTLE,
            linecolor=BORDER_SUBTLE,
            zerolinecolor=BORDER_SUBTLE,
            tickfont=dict(color=TEXT_SECONDARY),
        ),
        yaxis=dict(
            gridcolor=BORDER_SUBTLE,
            linecolor=BORDER_SUBTLE,
            zerolinecolor=BORDER_SUBTLE,
            tickfont=dict(color=TEXT_SECONDARY),
        ),
        colorway=[ACCENT_GOLD, SUCCESS_GREEN, "#58a6ff", "#f778ba", "#d29922"],
        margin=dict(l=20, r=20, t=40, b=20),
    )
)

# ---------------------------------------------------------------------------
# CSS — injected once via st.markdown
# ---------------------------------------------------------------------------
CUSTOM_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,500;0,9..40,700;1,9..40,400&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"] {{
    background-color: {BG_DARK};
    color: {TEXT_PRIMARY};
    font-family: 'DM Sans', sans-serif;
}}

[data-testid="stSidebar"] {{
    background-color: {BG_CARD};
    border-right: 1px solid {BORDER_SUBTLE};
}}

[data-testid="stSidebar"] .stRadio label span {{
    color: {TEXT_PRIMARY};
    font-weight: 500;
}}

[data-testid="stSidebar"] .stRadio label span[data-checked="true"] {{
    color: {ACCENT_GOLD};
}}

h1, h2, h3 {{
    font-family: 'Space Grotesk', sans-serif;
    color: {TEXT_PRIMARY};
}}

h1 {{
    background: linear-gradient(135deg, {ACCENT_GOLD} 0%, #f5d76e 50%, {ACCENT_GOLD_DIM} 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2rem !important;
    letter-spacing: -0.02em;
}}

[data-testid="stMetric"] {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 12px;
    padding: 1rem 1.25rem;
}}

[data-testid="stMetricLabel"] {{
    color: {TEXT_SECONDARY} !important;
    font-size: 0.8rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}

[data-testid="stMetricValue"] {{
    color: {ACCENT_GOLD} !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1.8rem !important;
}}

[data-testid="stDataFrame"] {{
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid {BORDER_SUBTLE};
}}

[data-testid="stDataFrame"] thead tr th {{
    background: {BG_CARD} !important;
    color: {ACCENT_GOLD} !important;
    font-family: 'Space Grotesk', sans-serif;
    text-transform: uppercase;
    font-size: 0.75rem;
    letter-spacing: 0.06em;
}}

[data-testid="stDataFrame"] tbody tr td {{
    background: {BG_DARK} !important;
    color: {TEXT_PRIMARY} !important;
    border-bottom: 1px solid {BORDER_SUBTLE} !important;
}}

div[data-testid="stButton"] > button {{
    background: linear-gradient(135deg, {ACCENT_GOLD} 0%, {ACCENT_GOLD_DIM} 100%);
    color: {BG_DARK};
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-weight: 700;
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: 0.03em;
    transition: all 0.2s ease;
    width: 100%;
}}

div[data-testid="stButton"] > button:hover {{
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(232, 185, 49, 0.3);
}}

div[data-testid="stButton"] > button:active {{
    transform: translateY(0px);
}}

.stSuccess {{
    background: rgba(63, 185, 80, 0.1);
    border: 1px solid rgba(63, 185, 80, 0.3);
    border-radius: 12px;
    color: {SUCCESS_GREEN};
}}

.stError {{
    background: rgba(248, 81, 73, 0.1);
    border: 1px solid rgba(248, 81, 73, 0.3);
    border-radius: 12px;
    color: {DANGER_RED};
}}

.stWarning {{
    background: rgba(210, 153, 34, 0.1);
    border: 1px solid rgba(210, 153, 34, 0.3);
    border-radius: 12px;
}}

.stSelectbox > div > div {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
}}

.stNumberInput > div > div > input {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    color: {TEXT_PRIMARY};
}}

.section-divider {{
    border: 0;
    border-top: 1px solid {BORDER_SUBTLE};
    margin: 2rem 0;
}}

.page-header {{
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 2rem;
    padding-bottom: 1rem;
    border-bottom: 1px solid {BORDER_SUBTLE};
}}

.page-header h2 {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.6rem;
    font-weight: 700;
    color: {TEXT_PRIMARY};
    margin: 0;
}}

.page-header .page-subtitle {{
    color: {TEXT_SECONDARY};
    font-size: 0.9rem;
    margin: 0;
    margin-top: 0.25rem;
}}

.card {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 12px;
    padding: 1.5rem;
    transition: border-color 0.2s ease;
}}

.card:hover {{
    border-color: {ACCENT_GOLD_DIM};
}}

.prediction-result {{
    background: linear-gradient(135deg, rgba(232, 185, 49, 0.08) 0%, rgba(232, 185, 49, 0.02) 100%);
    border: 1px solid rgba(232, 185, 49, 0.3);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
}}

.prediction-result .probability {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3.5rem;
    font-weight: 700;
    color: {ACCENT_GOLD};
    line-height: 1;
    margin: 0.5rem 0;
}}

.prediction-result .label {{
    font-size: 1.1rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}}

.prediction-result .label.success {{
    color: {SUCCESS_GREEN};
}}

.prediction-result .label.failure {{
    color: {DANGER_RED};
}}

.insight-badge {{
    display: inline-block;
    padding: 0.3rem 0.8rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}

.insight-badge.best {{
    background: rgba(63, 185, 80, 0.15);
    color: {SUCCESS_GREEN};
    border: 1px solid rgba(63, 185, 80, 0.3);
}}

.insight-badge.baseline {{
    background: rgba(139, 148, 158, 0.15);
    color: {TEXT_SECONDARY};
    border: 1px solid rgba(139, 148, 158, 0.3);
}}

.cluster-tag {{
    display: inline-block;
    padding: 0.15rem 0.6rem;
    border-radius: 4px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 0.1rem;
}}

footer {{
    visibility: hidden;
}}
"""


def _inject_css() -> None:
    st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
@st.cache_data
def _load_prepared_data() -> pd.DataFrame:
    raw_df = load_dataset(get_dataset_path())
    prepared_df, _, _, _ = build_temporal_labeled_frames(
        raw_df, holdout_year=2025, quantile=0.7
    )
    return prepared_df


@st.cache_resource
def _load_model_bundle() -> ModelBundle:
    return load_bundle(get_artifact_dir())


def _page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h2>{title}</h2>
                <p class="page-subtitle">{subtitle}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def _page_overview(df: pd.DataFrame) -> None:
    _page_header("Overview", "Dataset at a glance")

    summary = build_eda_summary(df)
    overview = summary["dataset_overview"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Movies", f"{int(overview['row_count']):,}")
    with col2:
        st.metric("Features", int(overview["column_count"]))
    with col3:
        st.metric(
            "Year Range",
            f"{int(overview['year_min'])}–{int(overview['year_max'])}",
        )
    with col4:
        st.metric("Success Rate", f"{overview['success_rate']:.1%}")

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    st.markdown("### Missing Values")
    missing = summary["missing_report"]
    missing = missing[missing["missing_count"] > 0].sort_values(
        "missing_count", ascending=False
    )
    if missing.empty:
        st.success("No missing values detected in any column.")
    else:
        fig_missing = go.Figure(
            go.Bar(
                x=missing["missing_count"].head(15),
                y=missing.index[:15],
                orientation="h",
                marker=dict(
                    color=missing["missing_count"].head(15),
                    colorscale=[[0, BORDER_SUBTLE], [1, DANGER_RED]],
                ),
            )
        )
        fig_missing.update_layout(
            template=PLOTLY_TEMPLATE,
            height=400,
            yaxis=dict(autorange="reversed"),
            xaxis_title="Missing Count",
        )
        st.plotly_chart(fig_missing, use_container_width=True)


def _page_eda(df: pd.DataFrame) -> None:
    _page_header("Exploratory Data Analysis", "Distributions, correlations, and trends")

    # Row 1: two charts side by side
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Movies by Year")
        year_counts = df["release_year"].value_counts().sort_index()
        fig_year = go.Figure(
            go.Bar(
                x=year_counts.index.astype(str),
                y=year_counts.values,
                marker=dict(
                    color=year_counts.values,
                    colorscale=[[0, ACCENT_GOLD_DIM], [1, ACCENT_GOLD]],
                    line=dict(width=0),
                ),
                hovertemplate="Year %{x}<br>Count: %{y:,}<extra></extra>",
            )
        )
        fig_year.update_layout(
            template=PLOTLY_TEMPLATE,
            height=380,
            xaxis_title="Release Year",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_year, use_container_width=True)

    with c2:
        st.markdown("#### Vote Average Distribution")
        fig_vote = go.Figure(
            go.Histogram(
                x=df["vote_average"],
                nbinsx=30,
                marker=dict(
                    color=ACCENT_GOLD,
                    line=dict(color=BG_DARK, width=1),
                ),
                hovertemplate="Rating: %{x}<br>Count: %{y:,}<extra></extra>",
            )
        )
        fig_vote.update_layout(
            template=PLOTLY_TEMPLATE,
            height=380,
            xaxis_title="Vote Average",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_vote, use_container_width=True)

    # Row 2: scatter
    st.markdown("#### Popularity vs. Vote Count by Success")
    sample = df.sample(min(5000, len(df)), random_state=42)
    fig_scatter = go.Figure()
    for label, color, name in [
        (1, SUCCESS_GREEN, "Success"),
        (0, TEXT_MUTED, "Not Success"),
    ]:
        mask = sample["is_success"] == label
        fig_scatter.add_trace(
            go.Scatter(
                x=sample.loc[mask, "vote_count"],
                y=sample.loc[mask, "popularity"],
                mode="markers",
                marker=dict(color=color, size=5, opacity=0.6),
                name=name,
                hovertemplate="Vote Count: %{x}<br>Popularity: %{y:.1f}<extra></extra>",
            )
        )
    fig_scatter.update_layout(
        template=PLOTLY_TEMPLATE,
        height=420,
        xaxis_title="Vote Count",
        yaxis_title="Popularity",
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_SECONDARY, size=12),
        ),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)


def _page_model_comparison() -> None:
    _page_header("Model Benchmark", "Supervised models evaluated on 2025 holdout set")

    artifact_dir = get_artifact_dir()
    metrics_path = Path(artifact_dir) / "supervised_metrics.csv"
    if not metrics_path.exists():
        st.warning("No trained metrics. Run: python scripts/train_pipeline.py")
        return

    metrics = pd.read_csv(metrics_path)
    best_idx = metrics["f1"].idxmax()
    best_name = metrics.loc[best_idx, "model"]

    # Best model banner
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:1rem; margin-bottom:2rem;
                    background:{BG_CARD}; border:1px solid {BORDER_SUBTLE};
                    border-radius:12px; padding:1.25rem 1.5rem;">
            <span class="insight-badge best">Best Model</span>
            <span style="font-family:'Space Grotesk',sans-serif; font-size:1.3rem;
                         font-weight:700; color:{ACCENT_GOLD};">
                {best_name.replace('_', ' ').title()}
            </span>
            <span style="color:{TEXT_SECONDARY}; font-size:0.9rem; margin-left:auto;">
                F1 = {metrics.loc[best_idx, 'f1']:.4f}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Horizontal bar chart
    fig = go.Figure()
    colors = []
    for _, row in metrics.iterrows():
        if row["model"] == "dummy_baseline":
            colors.append(TEXT_MUTED)
        elif row["model"] == best_name:
            colors.append(ACCENT_GOLD)
        else:
            colors.append(BORDER_SUBTLE)

    fig.add_trace(
        go.Bar(
            y=metrics["model"].str.replace("_", " ").str.title(),
            x=metrics["f1"],
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(width=0),
            ),
            text=metrics["f1"].apply(lambda v: f"{v:.4f}"),
            textposition="outside",
            textfont=dict(color=TEXT_SECONDARY, size=12),
            hovertemplate="F1: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=320,
        xaxis_title="F1 Score",
        xaxis=dict(range=[0, metrics["f1"].max() * 1.25]),
        yaxis=dict(autorange="reversed"),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Full metrics table
    st.markdown("#### All Metrics")
    st.dataframe(
        metrics.style.format(
            {c: "{:.4f}" for c in ["f1", "precision", "recall", "accuracy", "roc_auc"]}
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Radar chart comparing all non-baseline models
    st.markdown("#### Multi-Metric Comparison")
    radar_metrics = ["f1", "precision", "recall", "accuracy", "roc_auc"]
    non_baseline = metrics[metrics["model"] != "dummy_baseline"].copy()
    fig_radar = go.Figure()
    for _, row in non_baseline.iterrows():
        fig_radar.add_trace(
            go.Scatterpolar(
                r=[row[m] for m in radar_metrics],
                theta=[m.replace("_", " ").upper() for m in radar_metrics],
                fill="toself",
                name=row["model"].replace("_", " ").title(),
                opacity=0.5,
            )
        )
    fig_radar.update_layout(
        template=PLOTLY_TEMPLATE,
        height=450,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True, range=[0, 1], gridcolor=BORDER_SUBTLE, tickfont=dict(size=10)
            ),
            angularaxis=dict(gridcolor=BORDER_SUBTLE, tickfont=dict(color=TEXT_SECONDARY)),
        ),
        legend=dict(font=dict(color=TEXT_SECONDARY, size=11)),
    )
    st.plotly_chart(fig_radar, use_container_width=True)


def _page_predict(df: pd.DataFrame) -> None:
    _page_header("Predict", "Input movie metadata to get a success probability")

    try:
        bundle = _load_model_bundle()
    except FileNotFoundError:
        st.error("Model bundle not found. Train first: python scripts/train_pipeline.py")
        return

    genre_options = sorted(df["primary_genre"].dropna().unique().tolist())
    lang_options = sorted(df["original_language"].dropna().unique().tolist())
    if not genre_options or not lang_options:
        st.error("Dataset has empty genre/language options.")
        return

    with st.container():
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("#### Release Info")
            release_year = st.number_input(
                "Year", min_value=2021, max_value=2026, value=2025, key="py"
            )
            release_month = st.number_input(
                "Month", min_value=1, max_value=12, value=6, key="pm"
            )
            release_day = st.number_input(
                "Day", min_value=1, max_value=31, value=15, key="pd"
            )
        with col2:
            st.markdown("#### Content")
            primary_genre = st.selectbox("Primary Genre", genre_options[:30], key="pg")
            genre_count = st.number_input(
                "Genre Count", min_value=1, max_value=5, value=2, key="gc"
            )
            overview_word_count = st.number_input(
                "Overview Words", min_value=1, max_value=500, value=50, key="ow"
            )
            title_word_count = st.number_input(
                "Title Words", min_value=1, max_value=15, value=3, key="tw"
            )
        with col3:
            st.markdown("#### Metadata")
            has_poster = st.selectbox("Has Poster", [0, 1], index=1, key="hp")
            original_language = st.selectbox(
                "Original Language", lang_options[:30], key="ol"
            )
            st.caption(
                ":grey[Leakage-safe: vote/popularity features excluded from inference.]"
            )

    if st.button("Predict Success", key="predict_btn"):
        frame = build_single_prediction_frame(
            release_year=cast(int, release_year),
            release_month=cast(int, release_month),
            release_day=cast(int, release_day),
            primary_genre=cast(str, primary_genre),
            genre_count=cast(int, genre_count),
            overview_word_count=cast(int, overview_word_count),
            title_word_count=cast(int, title_word_count),
            has_poster=cast(int, has_poster),
            original_language=cast(str, original_language),
        )
        prob = float(bundle.estimator.predict_proba(frame)[0][1])
        pred = int(bundle.estimator.predict(frame)[0])

        label_class = "success" if pred == 1 else "failure"
        label_text = "SUCCESS" if pred == 1 else "NOT SUCCESS"

        st.markdown(
            f"""
            <div class="prediction-result">
                <div style="color:{TEXT_SECONDARY}; font-size:0.85rem;
                            text-transform:uppercase; letter-spacing:0.1em;">
                    Predicted Probability
                </div>
                <div class="probability">{prob:.2%}</div>
                <div class="label {label_class}">{label_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Gauge chart
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number=dict(suffix="%", font=dict(size=40, family="Space Grotesk")),
                gauge=dict(
                    axis=dict(range=[0, 100], tickcolor=TEXT_MUTED, ticksuffix="%"),
                    bar=dict(color=ACCENT_GOLD, thickness=0.7),
                    bgcolor=BG_CARD,
                    bordercolor=BORDER_SUBTLE,
                    steps=[
                        dict(range=[0, 40], color="rgba(248,81,73,0.15)"),
                        dict(range=[40, 60], color="rgba(210,153,34,0.15)"),
                        dict(range=[60, 100], color="rgba(63,185,80,0.15)"),
                    ],
                    threshold=dict(
                        line=dict(color=ACCENT_GOLD, width=3),
                        thickness=0.8,
                        value=prob * 100,
                    ),
                ),
                title=dict(
                    text="Success Probability",
                    font=dict(color=TEXT_SECONDARY, size=14),
                ),
            )
        )
        fig_gauge.update_layout(
            template=PLOTLY_TEMPLATE,
            height=300,
            margin=dict(t=80, b=20),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)


def _page_clusters(df: pd.DataFrame) -> None:
    _page_header("Clusters", "Unsupervised movie audience segmentation")

    with st.spinner("Running KMeans and DBSCAN on the full dataset..."):
        clustering = run_clustering_analysis(df)

    # Metrics summary
    st.markdown("#### Cluster Quality")
    st.dataframe(clustering.metrics, use_container_width=True, hide_index=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Cluster profiles
    st.markdown("#### Cluster Profiles")
    profiles = clustering.cluster_profiles
    st.dataframe(profiles, use_container_width=True, hide_index=True)

    # Visualize clusters from KMeans
    kmeans_df = clustering.kmeans_labeled
    if "cluster_kmeans" in kmeans_df.columns and len(kmeans_df) > 100:
        st.markdown("#### KMeans Visualization")
        sample = kmeans_df.sample(min(3000, len(kmeans_df)), random_state=42)
        fig_clusters = go.Figure()
        cluster_ids = sorted(sample["cluster_kmeans"].unique())
        palette = [ACCENT_GOLD, SUCCESS_GREEN, "#58a6ff", "#f778ba", "#d29922", "#8b949e"]
        for i, cid in enumerate(cluster_ids):
            mask = sample["cluster_kmeans"] == cid
            fig_clusters.add_trace(
                go.Scatter(
                    x=sample.loc[mask, "vote_count"],
                    y=sample.loc[mask, "popularity"],
                    mode="markers",
                    marker=dict(
                        color=palette[i % len(palette)],
                        size=5,
                        opacity=0.6,
                    ),
                    name=f"Cluster {cid}",
                    hovertemplate="Cluster %s<br>Vote Count: %%{x}<br>Popularity: %%{y:.1f}<extra></extra>"
                    % cid,
                )
            )
        fig_clusters.update_layout(
            template=PLOTLY_TEMPLATE,
            height=450,
            xaxis_title="Vote Count",
            yaxis_title="Popularity",
            legend=dict(font=dict(color=TEXT_SECONDARY, size=11)),
        )
        st.plotly_chart(fig_clusters, use_container_width=True)


def _page_insights() -> None:
    _page_header("Insights", "Summary findings and model explainability")

    artifact_dir = get_artifact_dir()

    # Supervised metrics
    model_path = Path(artifact_dir) / "supervised_metrics.csv"
    if model_path.exists():
        metrics = pd.read_csv(model_path)
        best_idx = metrics["f1"].idxmax()
        st.markdown(
            f"""
            <div style="display:flex; gap:1rem; margin-bottom:1.5rem;
                        flex-wrap:wrap;">
                <div class="card" style="flex:1; min-width:200px;">
                    <div style="color:{TEXT_SECONDARY}; font-size:0.75rem;
                                text-transform:uppercase; letter-spacing:0.08em;">
                        Best Model
                    </div>
                    <div style="font-family:'Space Grotesk',sans-serif;
                                font-size:1.4rem; font-weight:700;
                                color:{ACCENT_GOLD}; margin-top:0.25rem;">
                        {metrics.loc[best_idx, 'model'].replace('_', ' ').title()}
                    </div>
                </div>
                <div class="card" style="flex:1; min-width:200px;">
                    <div style="color:{TEXT_SECONDARY}; font-size:0.75rem;
                                text-transform:uppercase; letter-spacing:0.08em;">
                        Best F1 Score
                    </div>
                    <div style="font-family:'Space Grotesk',sans-serif;
                                font-size:1.4rem; font-weight:700;
                                color:{SUCCESS_GREEN}; margin-top:0.25rem;">
                        {metrics.loc[best_idx, 'f1']:.4f}
                    </div>
                </div>
                <div class="card" style="flex:1; min-width:200px;">
                    <div style="color:{TEXT_SECONDARY}; font-size:0.75rem;
                                text-transform:uppercase; letter-spacing:0.08em;">
                        Models Trained
                    </div>
                    <div style="font-family:'Space Grotesk',sans-serif;
                                font-size:1.4rem; font-weight:700;
                                color:{TEXT_PRIMARY}; margin-top:0.25rem;">
                        {len(metrics)} <span style="font-size:0.8rem;
                        color:{TEXT_SECONDARY}">+ baseline</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Feature importance
    feat_path = Path(artifact_dir) / "feature_importance.csv"
    if feat_path.exists():
        st.markdown("#### Feature Importance")
        importance = pd.read_csv(feat_path)
        if not importance.empty:
            fig_imp = go.Figure(
                go.Bar(
                    y=importance["feature"],
                    x=importance["importance"],
                    orientation="h",
                    marker=dict(
                        color=importance["importance"],
                        colorscale=[[0, BORDER_SUBTLE], [1, ACCENT_GOLD]],
                    ),
                    text=importance["importance"].apply(lambda v: f"{v:.4f}"),
                    textposition="outside",
                    textfont=dict(color=TEXT_SECONDARY, size=11),
                )
            )
            fig_imp.update_layout(
                template=PLOTLY_TEMPLATE,
                height=max(300, len(importance) * 35),
                xaxis_title="Importance",
                yaxis=dict(autorange="reversed"),
                showlegend=False,
            )
            st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Clustering
    cluster_path = Path(artifact_dir) / "clustering_metrics.csv"
    if cluster_path.exists():
        st.markdown("#### Clustering Quality")
        st.dataframe(
            pd.read_csv(cluster_path), use_container_width=True, hide_index=True
        )

    profile_path = Path(artifact_dir) / "cluster_profiles.csv"
    if profile_path.exists():
        st.markdown("#### Cluster Profiles")
        st.dataframe(
            pd.read_csv(profile_path), use_container_width=True, hide_index=True
        )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # Key insights
    st.markdown("#### Key Findings")
    st.markdown(
        """
        <div class="card">
            <ul style="color:#8b949e; line-height:2;">
                <li><strong style="color:#e6edf3">Temporal integrity:</strong>
                    The holdout split (2025 test) gives realistic forward-looking
                    evaluation — no future data leaks into training.</li>
                <li><strong style="color:#e6edf3">Logistic Regression leads:</strong>
                    On leakage-free features, simpler models generalize better than
                    complex ensembles, suggesting the signal is relatively linear.</li>
                <li><strong style="color:#e6edf3">Baseline beats nothing:</strong>
                    The dummy baseline (F1 = 0.0) confirms all supervised models
                    learn genuine patterns.</li>
                <li><strong style="color:#e6edf3">Audience clusters exist:</strong>
                    KMeans and DBSCAN identify distinct movie segments with
                    different success rate profiles.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Run Streamlit application with cinematic dark theme."""
    st.set_page_config(
        page_title="TMDB Movie Success Prediction",
        page_icon="🎬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    st.title("TMDB Movie Success Prediction")
    st.caption(
        "2021–2025 · Supervised + Unsupervised ML · Leakage-Free Evaluation"
    )

    df = _load_prepared_data()

    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "EDA", "Model Benchmark", "Predict", "Clusters", "Insights"],
        label_visibility="collapsed",
    )

    if page == "Overview":
        _page_overview(df)
    elif page == "EDA":
        _page_eda(df)
    elif page == "Model Benchmark":
        _page_model_comparison()
    elif page == "Predict":
        _page_predict(df)
    elif page == "Clusters":
        _page_clusters(df)
    else:
        _page_insights()


if __name__ == "__main__":
    main()
