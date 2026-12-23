"""Member 4: GreenSort Streamlit application.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from src.config import CLASSES, MODEL_DIR, OUTPUT_DIR, PROJECT_ROOT, SAMPLE_DIR
from src.image_quality import analyse_regions, find_duplicate, image_fingerprint
from src.planning import plan_collection, rank_areas
from src.predict import GreenSortPredictor

try:  # Structured municipal module (simulated prototype data; see README).
    from src.structured_data import AREAS, COLLECTION_METHODS, SOURCES
    from src.structured_predict import StructuredPredictor, structured_models_available
except Exception:  # pragma: no cover - app must still run without it
    AREAS, COLLECTION_METHODS, SOURCES = [], [], []
    StructuredPredictor = None  # type: ignore[assignment]

    def structured_models_available() -> bool:  # type: ignore[no-redef]
        return False


@st.cache_resource
def load_predictor() -> GreenSortPredictor:
    return GreenSortPredictor(MODEL_DIR)


@st.cache_data
def load_metrics() -> dict:
    path = OUTPUT_DIR / "metrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def load_predictions() -> pd.DataFrame:
    path = OUTPUT_DIR / "test_predictions.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_resource
def load_structured_predictor():
    """Structured municipal models, or None if not trained yet."""
    if StructuredPredictor is None or not structured_models_available():
        return None
    try:
        return StructuredPredictor()
    except Exception:
        return None


@st.cache_data
def load_cluster_profiles() -> pd.DataFrame:
    path = OUTPUT_DIR / "cluster_profiles.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def inject_ui() -> None:
    """GreenSort's distinctive eco-command-centre visual identity."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=Space+Grotesk:wght@500;600;700&display=swap');
        :root{--gs-ink:#eafff2;--gs-muted:#a9c7b4;--gs-lime:#b7f34a;--gs-mint:#37e6a0;--gs-cyan:#37c8e6;--gs-panel:rgba(10,38,29,.78);--gs-line:rgba(183,243,74,.22)}
        html,body,[class*="css"]{font-family:Inter,system-ui,sans-serif}
        .stApp{background:radial-gradient(circle at 8% 0%,rgba(55,230,160,.22),transparent 32rem),radial-gradient(circle at 92% 8%,rgba(55,200,230,.16),transparent 30rem),linear-gradient(145deg,#04140e 0%,#071f16 48%,#03100b 100%);color:var(--gs-ink)}
        .block-container{max-width:1440px;padding-top:1.2rem;padding-bottom:3rem}
        h1,h2,h3{font-family:"Space Grotesk",Inter,sans-serif!important;letter-spacing:-.025em;color:var(--gs-ink)!important}
        p,li,label,.stCaption{color:#cfe8d8}
        [data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(5,28,19,.98),rgba(3,18,12,.98));border-right:1px solid var(--gs-line)}
        [data-testid="stSidebar"] *{color:var(--gs-ink)}
        .gs-hero{position:relative;overflow:hidden;border:1px solid var(--gs-line);border-radius:28px;padding:34px 38px;margin:4px 0 22px;background:linear-gradient(120deg,rgba(13,64,42,.92),rgba(5,35,35,.88) 58%,rgba(18,64,31,.9));box-shadow:0 24px 70px rgba(0,0,0,.38),inset 0 1px 0 rgba(255,255,255,.08)}
        .gs-hero:before{content:"";position:absolute;width:430px;height:430px;border:1px solid rgba(183,243,74,.28);border-radius:50%;right:-130px;top:-220px;box-shadow:0 0 0 52px rgba(183,243,74,.045),0 0 0 112px rgba(55,230,160,.035),0 0 90px rgba(55,230,160,.18)}
        .gs-kicker{display:inline-flex;gap:8px;align-items:center;color:#07150d;background:var(--gs-lime);font-weight:800;font-size:.72rem;letter-spacing:.16em;text-transform:uppercase;padding:7px 11px;border-radius:999px}
        .gs-hero h1{font-size:clamp(2.6rem,6vw,5.4rem);line-height:.92;margin:18px 0 14px;max-width:850px}
        .gs-hero h1 span{color:var(--gs-lime);text-shadow:0 0 28px rgba(183,243,74,.35)}
        .gs-hero p{position:relative;z-index:1;font-size:1.08rem;line-height:1.65;max-width:820px;color:#d8f3e2;margin:0}
        .gs-flow{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-top:26px;position:relative;z-index:1}
        .gs-step{background:rgba(255,255,255,.065);border:1px solid rgba(255,255,255,.1);border-radius:16px;padding:13px 14px;backdrop-filter:blur(10px)}
        .gs-step b{display:block;color:var(--gs-lime);font-size:.78rem;letter-spacing:.12em;text-transform:uppercase}.gs-step span{font-size:.92rem;color:#eafff2}
        .gs-kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:0 0 20px}
        .gs-kpi{background:var(--gs-panel);border:1px solid var(--gs-line);border-radius:20px;padding:18px;box-shadow:0 14px 34px rgba(0,0,0,.24)}
        .gs-kpi small{display:block;color:var(--gs-muted);font-weight:700;letter-spacing:.1em;text-transform:uppercase}.gs-kpi strong{display:block;font-family:"Space Grotesk";font-size:2rem;margin:5px 0;color:#fff}.gs-kpi span{color:#cfe8d8;font-size:.9rem}
        .gs-section{display:flex;align-items:center;gap:12px;margin:22px 0 12px}.gs-section i{width:10px;height:34px;border-radius:99px;background:linear-gradient(var(--gs-lime),var(--gs-mint));box-shadow:0 0 18px rgba(183,243,74,.55)}.gs-section h2{margin:0;font-size:1.65rem}.gs-section p{margin:2px 0 0;color:var(--gs-muted)}
        .stTabs [data-baseweb="tab-list"]{gap:8px;background:rgba(4,24,16,.72);border:1px solid var(--gs-line);padding:7px;border-radius:18px;overflow-x:auto}
        .stTabs [data-baseweb="tab"]{border-radius:12px;padding:10px 16px;color:#cfe8d8;font-weight:700;white-space:nowrap}
        .stTabs [aria-selected="true"]{background:linear-gradient(120deg,var(--gs-lime),var(--gs-mint));color:#06150d!important;box-shadow:0 8px 24px rgba(55,230,160,.25)}
        [data-testid="stMetric"]{background:var(--gs-panel);border:1px solid var(--gs-line);border-radius:18px;padding:16px;box-shadow:0 12px 30px rgba(0,0,0,.2)}
        [data-testid="stMetricValue"]{color:#fff;font-family:"Space Grotesk"}[data-testid="stMetricLabel"]{color:var(--gs-muted)}
        [data-testid="stFileUploader"],[data-testid="stForm"],[data-testid="stDataFrame"]{background:rgba(7,31,22,.72);border:1px solid var(--gs-line);border-radius:20px;padding:14px}
        .stButton>button,.stDownloadButton>button{border:0;border-radius:999px;padding:11px 20px;font-weight:800;background:linear-gradient(120deg,var(--gs-lime),var(--gs-mint));color:#06150d;box-shadow:0 10px 26px rgba(55,230,160,.24);transition:.2s}
        .stButton>button:hover,.stDownloadButton>button:hover{transform:translateY(-2px);color:#06150d;box-shadow:0 14px 32px rgba(55,230,160,.34)}
        [data-testid="stImage"] img{border-radius:20px;border:1px solid var(--gs-line);box-shadow:0 18px 42px rgba(0,0,0,.3)}
        [data-testid="stAlert"]{border-radius:16px;border:1px solid var(--gs-line)}
        .gs-side-card{background:linear-gradient(145deg,rgba(183,243,74,.14),rgba(55,230,160,.06));border:1px solid var(--gs-line);border-radius:18px;padding:16px;margin:12px 0}.gs-side-card b{color:var(--gs-lime)}
        @media(max-width:900px){.gs-flow,.gs-kpis{grid-template-columns:1fr 1fr}.gs-hero{padding:26px 22px}}
        @media(max-width:560px){.gs-flow,.gs-kpis{grid-template-columns:1fr}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(metrics: dict) -> None:
    accuracy = 100 * metrics.get("classification_accuracy", 0)
    st.markdown(
        f"""
        <section class="gs-hero">
          <div class="gs-kicker">● Live circular-economy intelligence</div>
          <h1>Sort smarter.<br><span>Waste less.</span></h1>
          <p>GreenSort identifies waste from an image, estimates its recovery value, discovers pattern groups, recommends the right bin, and connects the decision to municipal collection planning.</p>
          <div class="gs-flow">
            <div class="gs-step"><b>01 Identify</b><span>Material + confidence</span></div>
            <div class="gs-step"><b>02 Value</b><span>Green Score</span></div>
            <div class="gs-step"><b>03 Group</b><span>Waste-pattern cluster</span></div>
            <div class="gs-step"><b>04 Recommend</b><span>Bin + human check</span></div>
            <div class="gs-step"><b>05 Plan</b><span>Forecast + routes</span></div>
          </div>
        </section>
        <div class="gs-kpis">
          <div class="gs-kpi"><small>Member 2 accuracy</small><strong>{accuracy:.1f}%</strong><span>714 held-out RealWaste images</span></div>
          <div class="gs-kpi"><small>Member 1 Green Score</small><strong>{metrics.get('green_score_mae',0):.2f} MAE</strong><span>Recovery-value regression</span></div>
          <div class="gs-kpi"><small>Member 3 clusters</small><strong>k = 6</strong><span>Silhouette {metrics.get('clustering_silhouette',0):.3f}</span></div>
          <div class="gs-kpi"><small>Duplicate safety</small><strong>0 leaks</strong><span>Near-duplicate groups kept together</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="gs-section"><i></i><div><h2>{title}</h2><p>{subtitle}</p></div></div>',
        unsafe_allow_html=True,
    )


def style_figure(fig, title: str | None = None):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(7,31,22,.45)",
        font={"family": "Inter", "color": "#eafff2"},
        title=title or fig.layout.title.text,
        margin={"l": 24, "r": 24, "t": 58, "b": 28},
        legend={"bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(gridcolor="rgba(183,243,74,.12)")
    fig.update_yaxes(gridcolor="rgba(183,243,74,.12)")
    return fig


def bin_style(bin_category: str) -> tuple[str, str]:
    return {
        "wet_organic": ("🟢", "Green bin"),
        "dry_recyclable": ("🔵", "Blue bin"),
        "dry_textile": ("🟣", "Textile collection"),
        "reject": ("🔴", "Reject/manual check"),
    }.get(bin_category, ("♻️", "Sorting bin"))


def show_result(image: Image.Image, result: dict) -> None:
    emoji, bin_name = bin_style(result["bin_category"])
    left, right = st.columns([1, 1.25])
    with left:
        st.image(image, caption="Waste image", width="stretch")
    with right:
        st.subheader(f"Member 2 prediction: {emoji} {result['predicted_class']}")
        st.markdown(f"**Member 4 recommended bin:** {result['recommended_bin']}")
        st.write(result["action"])
        metric_columns = st.columns(3)
        metric_columns[0].metric("Member 2 confidence", f"{100 * result['confidence']:.1f}%")
        metric_columns[1].metric("Member 1 Green Score", f"{result['green_score']:.0f}/100")
        metric_columns[2].metric("Member 3 cluster", str(result["cluster"]))

        if result["confidence"] < 0.50:
            st.warning(
                "Low confidence. Ask a person to verify this item before sorting."
            )
        elif result["bin_category"] == "reject":
            st.error("Do not mix this with recyclables. Send it for manual checking.")
        else:
            st.success(f"Sort into: {bin_name}")

    st.markdown("### Member-wise result for this image")
    member_results = pd.DataFrame(
        [
            {
                "Member": "Member 1 - Bharath J",
                "Model": "Green Score regression",
                "Result": f"{result['green_score']:.0f}/100",
                "Where to see it": "Green Score gauge below",
            },
            {
                "Member": "Member 2 - Darshan CK",
                "Model": "Waste-material classification",
                "Result": f"{result['predicted_class']} ({100 * result['confidence']:.1f}%)",
                "Where to see it": "Material name + top-3 chart below",
            },
            {
                "Member": "Member 3 - Harshith Vignesh S",
                "Model": "Image clustering",
                "Result": f"Cluster {result['cluster']}",
                "Where to see it": "Similar waste examples below",
            },
            {
                "Member": "Member 4 - Ajay Kumar S",
                "Model": "Streamlit application",
                "Result": result["recommended_bin"],
                "Where to see it": "Bin recommendation + Session dashboard",
            },
        ]
    )
    st.dataframe(member_results, width="stretch", hide_index=True)

    chart_columns = st.columns(2)
    with chart_columns[0]:
        top = pd.DataFrame(result["top_predictions"])
        fig = px.bar(
            top,
            x="probability",
            y="class_label",
            orientation="h",
            range_x=[0, 1],
            title="Member 2: Top material predictions",
            labels={"probability": "Probability", "class_label": "Material"},
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(style_figure(fig), width="stretch")
    with chart_columns[1]:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=result["green_score"],
                title={"text": "Member 1: Predicted Green Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#15803d"},
                    "steps": [
                        {"range": [0, 35], "color": "#fecaca"},
                        {"range": [35, 70], "color": "#fef3c7"},
                        {"range": [70, 100], "color": "#bbf7d0"},
                    ],
                },
            )
        )
        st.plotly_chart(style_figure(gauge), width="stretch")

    if result["similar_examples"]:
        st.subheader("Member 3: Similar waste examples from embedding space")
        columns = st.columns(6)
        for column, example in zip(columns, result["similar_examples"]):
            path = PROJECT_ROOT / example["file"]
            with column:
                if path.exists():
                    st.image(str(path), width="stretch")
                st.caption(
                    f"{example['label']}\n{100 * example['similarity']:.0f}% similar"
                )


def show_municipal_tab() -> None:
    """Member 4 integration of the structured municipal module.

    Honesty: no structured municipal dataset was supplied, so this tab runs
    on clearly labelled SIMULATED prototype data/models.  Metrics shown here
    describe the simulated data, not real municipal records.
    """
    section_heading("Municipal planning", "Forecast demand, classify structured loads, cluster areas, and plan collection capacity.")
    st.warning(
        "Simulated prototype data: no structured municipal dataset was "
        "supplied, so the forecast, tabular classifier and area clusters "
        "below are trained on simulated records (fixed seed), not real "
        "municipal data. Replace the CSVs in data/structured/ with a real "
        "supplied dataset and rerun train_structured.py to use real data."
    )
    structured = load_structured_predictor()
    if structured is None:
        st.info(
            "Structured models not found. Generate and train them with:\n\n"
            "`python -m src.structured_data`\n\n`python train_structured.py`"
        )
        return

    st.markdown("### Classify a waste load from structured attributes (Member 2)")
    with st.form("structured_load_form"):
        columns = st.columns(4)
        composition = {}
        defaults = {"organic": 40, "paper": 10, "plastic": 15, "glass": 5,
                    "metal": 5, "cardboard": 10, "textile": 5, "other": 10}
        for index, (material, default) in enumerate(defaults.items()):
            composition[f"{material}_share_pct"] = columns[index % 4].slider(
                f"{material.title()} share %", 0, 100, default)
        columns = st.columns(4)
        weight = columns[0].number_input("Weight (kg)", 1.0, 5000.0, 250.0)
        moisture = columns[1].slider("Moisture %", 0, 100, 35)
        contamination = columns[2].slider("Contamination %", 0, 100, 15)
        density = columns[3].number_input("Bulk density (kg/m3)", 20.0, 1500.0, 320.0)
        columns = st.columns(4)
        area = columns[0].selectbox("Area", AREAS)
        source = columns[1].selectbox("Source", SOURCES)
        method = columns[2].selectbox("Collection method", COLLECTION_METHODS)
        frequency = columns[3].selectbox("Collections per week", [1, 2, 3, 5, 7], index=2)
        submitted = st.form_submit_button("Predict category", type="primary")
    if submitted:
        total_share = sum(composition.values()) or 1
        attributes = {
            **{key: 100.0 * value / total_share for key, value in composition.items()},
            "weight_kg": weight, "moisture_pct": moisture,
            "contamination_pct": contamination, "bulk_density_kg_m3": density,
            "volume_m3": weight / density if density else 0.0,
            "area": area, "source": source, "collection_method": method,
            "collection_frequency_per_week": frequency,
        }
        result = structured.predict_category(attributes)
        st.success(
            f"Predicted category: **{result['predicted_category']}** "
            f"({100 * result['confidence']:.1f}% confidence) - {result['recommended_bin']}"
        )
        st.write(result["guidance"])
        probabilities = pd.DataFrame(result["probabilities"])
        st.plotly_chart(
            px.bar(probabilities, x="probability", y="category", orientation="h",
                   range_x=[0, 1], title="Category probabilities (simulated-data model)"),
            width="stretch",
        )

    st.markdown("### Next-7-days collection-demand forecast (Member 1)")
    forecast_area = st.selectbox("Forecast area", AREAS, key="forecast_area")
    try:
        forecast = structured.forecast_next_days(forecast_area, days=7)
        forecast["date"] = pd.to_datetime(forecast["date"]).dt.date
        st.plotly_chart(
            px.line(forecast, x="date", y="forecast_quantity_kg", markers=True,
                    title=f"Forecast waste quantity for {forecast_area} (simulated history)"),
            width="stretch",
        )
        st.dataframe(forecast, width="stretch", hide_index=True)
        st.caption(
            f"Total forecast: {forecast['forecast_quantity_kg'].sum():,.0f} kg over 7 days. "
            "Recursive forecast from the latest simulated history; weather, "
            "segregation, contamination and composition are carried forward "
            "from the last observed day, calendar/holiday features are exact."
        )
        st.markdown("### Route and bin-capacity plan")
        plan_columns = st.columns(3)
        truck_capacity = plan_columns[0].number_input(
            "Truck capacity (kg/trip)", 500.0, 20000.0, 5000.0, step=500.0
        )
        bin_capacity = plan_columns[1].number_input(
            "Bin capacity (kg/bin)", 50.0, 2000.0, 240.0, step=20.0
        )
        safety_margin = plan_columns[2].slider(
            "Safety margin %", 0, 50, 10
        )
        plan = plan_collection(
            forecast,
            truck_capacity_kg=truck_capacity,
            bin_capacity_kg=bin_capacity,
            safety_margin_pct=float(safety_margin),
        )
        summary = st.columns(4)
        summary[0].metric("Planned 7-day load", f"{plan['planned_quantity_kg'].sum():,.0f} kg")
        summary[1].metric("Truck trips (7 days)", int(plan["truck_trips_required"].sum()))
        summary[2].metric("Peak bins needed", int(plan["bins_required"].max()))
        summary[3].metric(
            "High-priority days",
            int((plan["collection_priority"] == "High").sum()),
        )
        st.dataframe(plan, width="stretch", hide_index=True)
        st.download_button(
            "Download collection plan",
            data=plan.to_csv(index=False).encode("utf-8"),
            file_name=f"greensort_collection_plan_{forecast_area}.csv",
            mime="text/csv",
        )
        if st.button("Rank all areas by collection priority"):
            with st.spinner("Forecasting all areas..."):
                plans = {
                    area_name: plan_collection(
                        structured.forecast_next_days(area_name, days=7),
                        truck_capacity_kg=truck_capacity,
                        bin_capacity_kg=bin_capacity,
                        safety_margin_pct=float(safety_margin),
                    )
                    for area_name in AREAS
                }
            ranking = rank_areas(plans)
            st.dataframe(ranking, width="stretch", hide_index=True)
            st.plotly_chart(
                px.bar(
                    ranking,
                    x="area",
                    y="forecast_7d_kg",
                    color="high_priority_days",
                    title="7-day forecast demand and collection priority by area",
                ),
                width="stretch",
            )
    except Exception as error:
        st.info(f"Forecast unavailable: {error}")

    st.markdown("### Area waste-stream clusters (Member 3)")
    if not structured.cluster_profiles.empty:
        display_columns = [c for c in [
            "cluster", "cluster_name", "area_months", "areas",
            "qty_per_household_kg", "segregation_rate_pct",
            "contamination_rate_pct", "organic_share_pct", "recommendation",
        ] if c in structured.cluster_profiles.columns]
        st.dataframe(structured.cluster_profiles[display_columns],
                     width="stretch", hide_index=True)
    cluster_plot = OUTPUT_DIR / "structured_area_cluster_pca.png"
    if cluster_plot.exists():
        st.image(str(cluster_plot),
                 caption="Area-month clusters in PCA space (simulated data)",
                 width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="GreenSort Command Centre",
        page_icon="♻️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_ui()
    with st.sidebar:
        st.markdown("## ♻️ GreenSort")
        st.caption("Circular-economy command centre")
        st.markdown(
            '<div class="gs-side-card"><b>Human-in-the-loop</b><br>'
            'Low confidence, reject waste, duplicates and multi-item images '
            'are flagged for human verification.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**Team**")
        st.caption("Member 1 · Bharath J — prediction")
        st.caption("Member 2 · Darshan CK — classification")
        st.caption("Member 3 · Harshith Vignesh S — clustering")
        st.caption("Member 4 · Ajay Kumar S — application")
        st.divider()
        st.caption("RealWaste image model + clearly labelled simulated municipal planning module.")

    try:
        predictor = load_predictor()
    except Exception as error:
        st.error("Trained models were not found or could not be loaded.")
        st.code(
            "python train_pipeline.py --dataset-dir ../greensort-realwaste-dataset\n"
            "streamlit run app.py",
            language="bash",
        )
        st.exception(error)
        return

    metrics = load_metrics()
    render_hero(metrics)
    test_predictions = load_predictions()
    cluster_profiles = load_cluster_profiles()
    if "sort_log" not in st.session_state:
        st.session_state.sort_log = []

    sort_tab, municipal_tab, dashboard_tab, model_tab, team_tab = st.tabs(
        ["◉ Sort waste", "⌁ Municipal planning", "▦ Session dashboard",
         "◈ Model performance", "◎ Dataset & team"]
    )

    with sort_tab:
        section_heading("Sort one waste item", "Upload, capture, or try a sample. Duplicate and multi-item safeguards run automatically.")
        input_method = st.radio(
            "Choose an image",
            ["Upload image", "Use camera", "Try a sample"],
            horizontal=True,
        )
        image: Image.Image | None = None
        source_name = ""
        if input_method == "Upload image":
            uploaded = st.file_uploader(
                "Upload a waste photo", type=["jpg", "jpeg", "png", "webp"]
            )
            if uploaded is not None:
                image = Image.open(BytesIO(uploaded.getvalue())).convert("RGB")
                source_name = uploaded.name
        elif input_method == "Use camera":
            captured = st.camera_input("Take a photo of the waste item")
            if captured is not None:
                image = Image.open(BytesIO(captured.getvalue())).convert("RGB")
                source_name = "camera-photo.jpg"
        else:
            sample_files = sorted((SAMPLE_DIR / "demo").glob("*.jpg"))
            if sample_files:
                selected = st.selectbox(
                    "Sample waste image",
                    sample_files,
                    format_func=lambda path: path.stem.replace("_", " "),
                )
                image = Image.open(selected).convert("RGB")
                source_name = selected.name
            else:
                st.info("No sample images found. Run train_pipeline.py first.")

        if image is not None:
            fingerprint = image_fingerprint(image)
            duplicate = find_duplicate(fingerprint, st.session_state.sort_log)
            with st.spinner("Sorting waste and checking image regions..."):
                result = predictor.predict(image)
                region_check = analyse_regions(image, predictor.predict, main_class=result["predicted_class"])
            show_result(image, result)
            if region_check["possible_multi_item"]:
                st.warning(
                    "Possible multi-item image: different regions strongly "
                    f"suggest {', '.join(region_check['confident_classes'])}. "
                    "The main result is one overall label and may be wrong. "
                    "Crop/photograph one waste item at a time, or verify manually."
                )
                st.dataframe(
                    pd.DataFrame(region_check["regions"]),
                    width="stretch",
                    hide_index=True,
                )
            allow_duplicate = False
            if duplicate is not None:
                st.warning(
                    f"This looks like a {duplicate['type']} duplicate of an item "
                    "already added to the session dashboard. Adding it again "
                    "would double-count it."
                )
                allow_duplicate = st.checkbox(
                    "This is a different physical item; add it anyway"
                )
            if st.button("Add this item to session dashboard", type="primary"):
                if duplicate is not None and not allow_duplicate:
                    st.error("Duplicate not added. Tick the confirmation box only if it is a different physical item.")
                else:
                    st.session_state.sort_log.append(
                        {
                            "time": datetime.now().strftime("%H:%M:%S"),
                            "source": source_name,
                            "material": result["predicted_class"],
                            "confidence_percent": round(100 * result["confidence"], 1),
                            "green_score": round(result["green_score"], 1),
                            "bin_category": result["bin_category"],
                            "recommended_bin": result["recommended_bin"],
                            "cluster": result["cluster"],
                            "possible_multi_item": region_check["possible_multi_item"],
                            "image_sha256": fingerprint["sha256"],
                            "image_dhash": fingerprint["dhash"],
                        }
                    )
                    st.success("Added to the session dashboard.")

    with municipal_tab:
        show_municipal_tab()

    with dashboard_tab:
        section_heading("Session impact dashboard", "Every confirmed item becomes a measurable sorting decision.")
        log = pd.DataFrame(st.session_state.sort_log)
        if log.empty:
            st.info("Sort an item and add it to the session dashboard.")
        else:
            columns = st.columns(4)
            columns[0].metric("Items sorted", len(log))
            columns[1].metric("Average Green Score", f"{log['green_score'].mean():.0f}")
            columns[2].metric(
                "Wet/organic items",
                int((log["bin_category"] == "wet_organic").sum()),
            )
            columns[3].metric(
                "Dry recyclable items",
                int((log["bin_category"] == "dry_recyclable").sum()),
            )
            chart_columns = st.columns(2)
            with chart_columns[0]:
                material_counts = (
                    log["material"].value_counts().rename_axis("material").reset_index(name="items")
                )
                st.plotly_chart(
                    style_figure(px.bar(material_counts, x="material", y="items", title="Items by material", color_discrete_sequence=["#b7f34a"])),
                    width="stretch",
                )
            with chart_columns[1]:
                bin_counts = (
                    log["recommended_bin"].value_counts().rename_axis("bin").reset_index(name="items")
                )
                st.plotly_chart(
                    style_figure(px.pie(bin_counts, names="bin", values="items", hole=0.52, title="Items by bin", color_discrete_sequence=["#b7f34a","#37e6a0","#37c8e6","#f4c95d","#ff7a7a"])),
                    width="stretch",
                )
            st.dataframe(log, width="stretch", hide_index=True)
            st.download_button(
                "Download session sorting log",
                data=log.to_csv(index=False).encode("utf-8"),
                file_name="greensort_session_log.csv",
                mime="text/csv",
            )
            if st.button("Clear session dashboard"):
                st.session_state.sort_log = []
                st.rerun()

    with model_tab:
        section_heading("Model evidence", "Static held-out evaluation — these results do not change per upload.")
        if metrics:
            columns = st.columns(4)
            columns[0].metric(
                "Classification accuracy",
                f"{100 * metrics.get('classification_accuracy', 0):.1f}%",
            )
            columns[1].metric(
                "Macro F1", f"{metrics.get('classification_macro_f1', 0):.3f}"
            )
            columns[2].metric(
                "Green Score MAE", f"{metrics.get('green_score_mae', 0):.2f}"
            )
            columns[3].metric(
                "Cluster silhouette",
                f"{metrics.get('clustering_silhouette', 0):.3f}",
            )
            st.write("**Selected models**")
            st.json(metrics.get("selected_models", {}))
        if not test_predictions.empty:
            fig = px.scatter(
                test_predictions,
                x="pca1",
                y="pca2",
                color=test_predictions["cluster"].astype(str),
                hover_data=["actual_class", "predicted_class", "confidence"],
                title="Member 3: Test waste images in PCA/cluster space",
                labels={"color": "Cluster"},
            )
            st.plotly_chart(style_figure(fig), width="stretch")
        if not cluster_profiles.empty:
            st.subheader("Cluster profiles")
            st.dataframe(cluster_profiles, width="stretch", hide_index=True)
        structured_metrics_path = OUTPUT_DIR / "structured_metrics.json"
        if structured_metrics_path.exists():
            structured_metrics = json.loads(
                structured_metrics_path.read_text(encoding="utf-8"))
            st.subheader("Structured municipal module (simulated prototype data)")
            st.caption(
                "Trained on simulated records, not real municipal data - see "
                "outputs/structured_evaluation_report.md."
            )
            forecast_metrics = structured_metrics.get("member1_forecast", {})
            tabular_metrics = structured_metrics.get("member2_tabular", {})
            clustering_metrics = structured_metrics.get("member3_clustering", {})
            columns = st.columns(4)
            columns[0].metric(
                "Forecast test MAE (kg)",
                f"{forecast_metrics.get('app_model_test_metrics', {}).get('mae_kg', 0):,.0f}",
            )
            columns[1].metric(
                "Forecast test R2",
                f"{forecast_metrics.get('app_model_test_metrics', {}).get('r2', 0):.3f}",
            )
            columns[2].metric(
                "Tabular test accuracy",
                f"{100 * tabular_metrics.get('test_accuracy', 0):.1f}%",
            )
            columns[3].metric(
                "Area-cluster silhouette",
                f"{clustering_metrics.get('silhouette', 0):.3f}",
            )
            for filename, caption in [
                ("structured_forecast_actual_vs_predicted.png",
                 "Member 1 structured forecast (simulated data)"),
                ("structured_tabular_confusion_matrix.png",
                 "Member 2 tabular confusion matrix (simulated data)"),
                ("structured_area_cluster_pca.png",
                 "Member 3 area-month clusters (simulated data)"),
            ]:
                path = OUTPUT_DIR / filename
                if path.exists():
                    st.image(str(path), caption=caption, width="stretch")
        for filename, caption in [
            ("waste_confusion_matrix.png", "Member 2 confusion matrix"),
            ("green_score_actual_vs_predicted.png", "Member 1 Green Score results"),
            ("waste_cluster_pca.png", "Member 3 cluster plot"),
        ]:
            path = OUTPUT_DIR / filename
            if path.exists():
                st.image(str(path), caption=caption, width="stretch")

    with team_tab:
        section_heading("Dataset and team", "Real landfill images, four connected ML responsibilities, one application.")
        st.markdown(
            """
            **Dataset:** RealWaste — real landfill waste images in 9 material
            classes: cardboard, food organics, glass, metal, miscellaneous
            trash, paper, plastic, textile trash, and vegetation.

            **Member 1 — Predictive modelling:** predicts a Green Score from
            the waste image embedding.

            **Member 2 — Classification:** predicts the waste material.

            **Member 3 — Clustering:** groups similar waste-image embeddings
            and profiles each cluster.

            **Member 4 — Application:** integrates all models into this
            Streamlit sorting application and session dashboard.

            Green Score is a project-defined recovery/composting value by
            material class; it is not a label supplied by RealWaste.

            **Structured municipal module (Municipal planning tab):**
            Member 1 also forecasts next-day collection demand per area,
            Member 2 also classifies waste loads from structured attributes,
            Member 3 also clusters area-month waste-stream profiles, and
            Member 4 integrates them into the Municipal planning tab.
            No structured municipal dataset was supplied, so this module is
            trained on clearly labelled **simulated prototype data** - its
            metrics describe the simulated data, not real municipal records.
            A real supplied CSV with the documented schema replaces it.
            """
        )
        if metrics:
            st.write(
                f"Images: {metrics.get('images_total', 0):,} total · "
                f"{metrics.get('images_train', 0):,} train · "
                f"{metrics.get('images_validation', 0):,} validation · "
                f"{metrics.get('images_test', 0):,} test"
            )
        st.caption(
            "Source: Single, Iranmanesh & Raad (2023), RealWaste, UCI Machine "
            "Learning Repository, DOI 10.24432/C5SS4G. Dataset licence stated "
            "in its README: CC BY-NC-SA 4.0."
        )


if __name__ == "__main__":
    main()
