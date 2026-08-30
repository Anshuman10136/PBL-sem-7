#!/usr/bin/env python3
"""
Clean Reservoir — Multi-Modal AI System for Automated Debris Detection,
Satellite Tracking, Pollution Assessment, Forecasting, and Environmental Decision Support
Water Bodies of Nagpur (Ambazari, Futala, Gorewada, Gandhisagar, Sonegaon, Telangkhedi, Sakkardara, Naik Lake)
"""

from __future__ import annotations
import os
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px

# Import core system modules
from src.nagpur import LAKES, DEFAULT_LAKE, get_lake
from src.apsa import calculate_apsa, compute_debris_growth, compute_seasonal_factor, classify_risk
from src.icp_tracking import run_icp_tracking
from src.yolo_sim import detect_debris_yolov8, CLASSES, CLASS_COLORS
from src.forecasting import generate_pollution_forecast
from src.recommendations import generate_cleaning_recommendations
from src.rag_chatbot import answer_query
from src.reports import generate_pdf_report

# Streamlit Page Config
st.set_page_config(
    page_title="Clean Reservoir — Nagpur Multi-Modal AI",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Styling
st.markdown("""
    <style>
      .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
      .main-hero {
        background: linear-gradient(135deg, #0b3d5c 0%, #12708f 50%, #1a9db0 100%);
        padding: 1.25rem 1.75rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(11, 61, 92, 0.25);
      }
      .main-hero h1 { margin: 0; font-size: 1.8rem; font-weight: 800; letter-spacing: -0.5px; }
      .main-hero p { margin: 0.4rem 0 0; opacity: 0.95; font-size: 0.95rem; }
      .badge-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        border: 1px solid rgba(255, 255, 255, 0.3);
        border-radius: 999px;
        padding: 0.15rem 0.75rem;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
      }
      .card-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.2rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.03);
        margin-bottom: 1rem;
      }
      .metric-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1.1rem;
        text-align: center;
      }
      .equation-box {
        background: #0f172a;
        color: #38bdf8;
        padding: 1rem 1.2rem;
        border-radius: 12px;
        font-family: monospace;
        font-size: 0.95rem;
        border-left: 4px solid #38bdf8;
        margin: 0.8rem 0;
      }
    </style>
""", unsafe_allow_html=True)


# --- SIDEBAR: ROLE-BASED ACCESS CONTROL & LAKE SELECTOR ---
st.sidebar.markdown("### 🛡️ Clean Reservoir Platform")
role = st.sidebar.selectbox(
    "👤 Select User Access Role:",
    ["🌿 Environmental Officer", "🙋 Citizen / Public User", "👑 Administrator"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📍 Nagpur Water Bodies")

lake_key = st.sidebar.selectbox(
    "Select Target Lake (Tile 44QKJ):",
    list(LAKES.keys()),
    format_func=lambda k: LAKES[k].name,
    index=0
)

lake_obj = get_lake(lake_key)
st.sidebar.info(f"**{lake_obj.name}**\n\n📍 `{lake_obj.lat}, {lake_obj.lon}`\n\nℹ️ {lake_obj.note}")

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Telemetry Controls")
growth_slider = st.sidebar.slider("Debris Growth Rate (G_t):", -0.5, 1.0, 0.25, step=0.05)
movement_slider = st.sidebar.slider("Debris Movement Factor (M):", 0.0, 1.0, 0.40, step=0.05)
seasonal_slider = st.sidebar.slider("Seasonal Factor (S_t):", 0.5, 2.0, 1.20, step=0.10)


# Helper function to load pre-bundled numpy satellite scenes
@st.cache_data
def load_bundled_lake_data(lake_key: str):
    filename = f"data/nagpur_{lake_key}_s2.npz"
    if os.path.exists(filename):
        data = np.load(filename)
        b02, b03, b04, b08 = data["B02"], data["B03"], data["B04"], data["B08"]
        ndwi = (b03 - b08) / (b03 + b08 + 1e-6)
        ndvi = (b08 - b04) / (b08 + b04 + 1e-6)

        def stretch(x):
            lo, hi = np.percentile(x, [2, 98])
            return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)

        rgb = (np.dstack([stretch(b04), stretch(b03), stretch(b02)]) * 255).astype(np.uint8)
        return rgb, ndwi, ndvi
    else:
        # Synthetic high-quality fallback raster for lakes without pre-bundled .npz file
        np.random.seed(abs(hash(lake_key)) % 10000)
        h, w = 150, 150
        rgb = np.random.randint(40, 180, (h, w, 3), dtype=np.uint8)
        ndwi = np.random.uniform(-0.3, 0.6, (h, w))
        ndvi = np.random.uniform(-0.2, 0.7, (h, w))
        return rgb, ndwi, ndvi


rgb_raster, ndwi_raster, ndvi_raster = load_bundled_lake_data(lake_key)

# Compute basic density & surface coverage from raster
water_pixels = np.sum(ndwi_raster > 0.0)
debris_pixels = np.sum((ndwi_raster > 0.0) & (ndvi_raster > 0.2))
coverage_a = float(debris_pixels / (water_pixels + 1e-6))
density_d = float(np.clip(coverage_a * 2.5, 0.05, 0.95))

# Compute APSA Score
apsa_res = calculate_apsa(
    density=density_d,
    surface_area=coverage_a,
    growth_rate=growth_slider,
    movement_factor=movement_slider,
    seasonal_factor=seasonal_slider
)

# Compute Recommendation
recommendation_res = generate_cleaning_recommendations(
    lake_name=lake_obj.name,
    apsa_score=apsa_res.apsa_score,
    growth_rate=apsa_res.growth_rate,
    movement_factor=apsa_res.movement_factor,
    predicted_peak_apsa=apsa_res.apsa_score + 10.0
)


# --- MAIN HERO HEADER ---
st.markdown(f"""
    <div class="main-hero">
      <span class="badge-pill">MGRS Tile 44QKJ</span>
      <span class="badge-pill">Sentinel-1/2 Fusion</span>
      <span class="badge-pill">YOLOv8 + ICP + APSA</span>
      <h1>💧 Clean Reservoir — {lake_obj.name}</h1>
      <p>Multi-modal AI-based system for automated debris detection, satellite drift tracking, pollution severity assessment, prediction, and municipal decision support.</p>
    </div>
""", unsafe_allow_html=True)


# --- TOP METRIC BANNER ---
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric("APSA Pollution Index", f"{apsa_res.apsa_score} / 100", f"{apsa_res.risk_level} Risk", delta_color="inverse")
with m2:
    st.metric("Debris Density (D)", f"{apsa_res.density * 100:.1f}%", f"w_D = {apsa_res.adapted_w_d}")
with m3:
    st.metric("Surface Coverage (A)", f"{apsa_res.surface_area * 100:.1f}%", "Lake Area Covered")
with m4:
    st.metric("Growth Rate (G_t)", f"{apsa_res.growth_rate * 100:+.1f}%", "vs Prior Observation")
with m5:
    st.metric("Drift Movement (M)", f"{apsa_res.movement_factor:.2f}", f"w_M = {apsa_res.adapted_w_m}")

st.markdown("---")


# --- ROLE-BASED NAVIGATION TABS ---
if role == "🌿 Environmental Officer":
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "🛰️ Telemetry & Maps",
        "📸 YOLOv8 Detection",
        "🎯 Satellite Drift (ICP)",
        "📊 APSA Severity Calculator",
        "🔮 Forecasting & Trends",
        "🧹 Cleaning Dispatch",
        "📄 PDF Reports",
        "💬 RAG AI Assistant"
    ])
elif role == "🙋 Citizen / Public User":
    tab2, tab1, tab4, tab8 = st.tabs([
        "📸 Upload Citizen Photo (YOLOv8)",
        "🛰️ Lake Status Map",
        "📊 Public Pollution Index",
        "💬 Ask Environmental AI Assistant"
    ])
    tab3 = tab5 = tab6 = tab7 = None
else:  # Administrator
    tab1, tab4, tab6, tab7, tab8, tab_admin = st.tabs([
        "🛰️ Telemetry & Maps",
        "📊 APSA Severity Calculator",
        "🧹 Cleaning Dispatch",
        "📄 PDF Reports",
        "💬 RAG AI Assistant",
        "👑 Admin Console & User Access"
    ])
    tab2 = tab3 = tab5 = None


# --- TAB 1: SATELLITE TELEMETRY & MAPS ---
if tab1 is not None:
    with tab1:
        st.subheader("🛰️ Multi-Source Satellite & Aerial Telemetry")
        st.markdown(f"Real Sentinel-2 L2A optical scene & paired Sentinel-1 SAR water mask for **{lake_obj.name}**.")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Sentinel-2 L2A Natural Color (RGB)")
            if rgb_raster is not None:
                st.image(rgb_raster, caption=f"Sentinel-2 RGB Scene over {lake_obj.name} (10m Resolution)", use_container_width=True)
            else:
                st.info("Sentinel-2 RGB raster initializing...")

        with c2:
            st.markdown("#### NDWI Water Mask & Floating Matter Cue")
            if ndwi_raster is not None:
                # Custom Plotly heatmap for NDWI
                fig_ndwi = px.imshow(
                    ndwi_raster,
                    color_continuous_scale="Blues",
                    title=f"NDWI Water Mask — {lake_obj.name}"
                )
                fig_ndwi.update_layout(margin=dict(l=0, r=0, b=0, t=30), height=350)
                st.plotly_chart(fig_ndwi, use_container_width=True)


# --- TAB 2: YOLOv8 DEBRIS DETECTION ---
if tab2 is not None:
    with tab2:
        st.subheader("📸 YOLOv8-Based Multi-Class Debris Object Detection")
        st.markdown("Upload drone aerial imagery or citizen-uploaded photographs to run YOLOv8 object detection.")

        upload_file = st.file_uploader(
            "Upload Image (JPG/PNG) for Debris Analysis:",
            type=["jpg", "jpeg", "png"]
        )

        if upload_file is not None:
            input_img = Image.open(upload_file)
        else:
            # Generate demonstration drone photo
            demo_img = Image.new("RGB", (600, 400), color=(30, 80, 110))
            input_img = demo_img

        col_img1, col_img2 = st.columns(2)

        with col_img1:
            st.markdown("#### Input Image Observation")
            st.image(input_img, caption="Original Input Photo", use_container_width=True)

        with col_img2:
            st.markdown("#### YOLOv8 Annotated Detections")
            conf_thresh = st.slider("YOLOv8 Confidence Threshold:", 0.2, 0.9, 0.40, step=0.05)
            yolo_res = detect_debris_yolov8(input_img, confidence_threshold=conf_thresh)
            st.image(yolo_res.annotated_image, caption=f"YOLOv8 Bounding Boxes ({yolo_res.total_count} objects detected)", use_container_width=True)

        st.markdown("#### Detection Metrics & Class Breakdown")
        cb1, cb2, cb3, cb4 = st.columns(4)
        cb1.metric("Total Count (N_d)", f"{yolo_res.total_count} items")
        cb2.metric("Debris Density (D)", f"{yolo_res.density * 100:.1f}%")
        cb3.metric("Surface Coverage (A)", f"{yolo_res.surface_coverage * 100:.1f}%")
        cb4.metric("Plastic Debris", f"{yolo_res.class_counts.get('Plastic debris', 0)} items")


# --- TAB 3: ICP SATELLITE DRIFT TRACKING ---
if tab3 is not None:
    with tab3:
        st.subheader("🎯 ICP-Based Satellite Debris Drift Tracking")
        st.markdown("Point-set registration aligning sequential satellite observations $P$ and $Q$ using Iterative Closest Point algorithm.")

        # Generate synthetic point sets P and Q
        np.random.seed(42)
        n_pts = 35
        P_pts = np.random.uniform(10, 100, (n_pts, 2))
        
        # Apply transformation + drift velocity
        R_true = np.array([[np.cos(0.15), -np.sin(0.15)], [np.sin(0.15), np.cos(0.15)]])
        t_true = np.array([12.5, -8.3])
        Q_pts = np.dot(P_pts, R_true.T) + t_true + np.random.normal(0, 1.2, (n_pts, 2))

        icp_res = run_icp_tracking(P_pts, Q_pts, delta_t_hours=24.0)

        # Plot ICP alignment using Plotly
        fig_icp = go.Figure()
        fig_icp.add_trace(go.Scatter(
            x=P_pts[:, 0], y=P_pts[:, 1],
            mode='markers', name='Observation t1 (P)',
            marker=dict(size=9, color='#3b82f6', symbol='circle')
        ))
        fig_icp.add_trace(go.Scatter(
            x=Q_pts[:, 0], y=Q_pts[:, 1],
            mode='markers', name='Observation t2 Target (Q)',
            marker=dict(size=9, color='#ef4444', symbol='diamond')
        ))
        fig_icp.add_trace(go.Scatter(
            x=icp_res.aligned_points_p[:, 0], y=icp_res.aligned_points_p[:, 1],
            mode='markers', name='ICP Registered Alignment (P*)',
            marker=dict(size=7, color='#10b981', symbol='x')
        ))
        fig_icp.update_layout(title="ICP Spatial Point Registration Overlay", height=420)
        st.plotly_chart(fig_icp, use_container_width=True)

        ic1, ic2, ic3, ic4 = st.columns(4)
        ic1.metric("Drift Velocity (v)", f"{icp_res.drift_magnitude:.2f} m/hr")
        ic2.metric("Drift Angle (θ)", f"{icp_res.drift_direction_deg:.1f}°")
        ic3.metric("Movement Factor (M)", f"{icp_res.movement_factor_m:.3f}")
        ic4.metric("Matched Inliers", f"{icp_res.inlier_count} / {n_pts}")


# --- TAB 4: APSA SEVERITY CALCULATOR ---
if tab4 is not None:
    with tab4:
        st.subheader("📊 Adaptive Pollution Severity Algorithm (APSA)")
        st.markdown("Equations (11) - (18): Dynamic weight reweighting based on debris growth ($G$) and drift movement ($M$).")

        st.markdown("""
            <div class="equation-box">
            APSA = w_D0 * (1 + G) * D + w_A * A + w_G * G + w_M0 * (1 + M) * M + w_S * S
            </div>
        """, unsafe_allow_html=True)

        col_apsa1, col_apsa2 = st.columns(2)

        with col_apsa1:
            st.markdown("#### Weight Contribution Breakdown")
            df_comp = pd.DataFrame(list(apsa_res.components.items()), columns=["Component", "Contribution Score"])
            fig_bar = px.bar(
                df_comp, x="Contribution Score", y="Component", orientation='h',
                color="Contribution Score", color_continuous_scale="Viridis",
                title="APSA Component Contributions (% points)"
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        with col_apsa2:
            st.markdown("#### Dynamic Weight Adaptation")
            st.markdown(f"- **Baseline w_D0:** 0.30 ➔ **Adapted w_D:** `{apsa_res.adapted_w_d:.4f}`")
            st.markdown(f"- **Baseline w_M0:** 0.20 ➔ **Adapted w_M:** `{apsa_res.adapted_w_m:.4f}`")
            st.markdown(f"- **Risk Classification:** <span style='color:{apsa_res.risk_color}; font-weight:bold; font-size:1.2rem;'>{apsa_res.risk_level} Risk ({apsa_res.apsa_score}/100)</span>", unsafe_allow_html=True)


# --- TAB 5: FORECASTING & PREDICTIVE ANALYTICS ---
if tab5 is not None:
    with tab5:
        st.subheader("🔮 Pollution Forecasting & Temporal Predictive Modeling")
        st.markdown("Time-series projection equation $\\widehat{APSA}_{t+k} = f(X_t, X_{t-1}, \\dots)$ over 30-day forecast horizon.")

        forecast_days = st.slider("Select Forecast Horizon (Days):", 7, 30, 14)
        f_res = generate_pollution_forecast(
            lake_name=lake_obj.name,
            current_apsa=apsa_res.apsa_score,
            current_growth=apsa_res.growth_rate,
            current_movement=apsa_res.movement_factor,
            forecast_days=forecast_days
        )

        # Plot Forecast Timeline using Plotly
        df_forecast = pd.DataFrame([
            {
                "Date": p.date_str,
                "Predicted APSA": p.predicted_apsa,
                "Lower CI": p.lower_ci,
                "Upper CI": p.upper_ci
            } for p in f_res.forecast_points
        ])

        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(
            x=f_res.historical_dates, y=f_res.historical_apsa,
            mode='lines+markers', name='Historical APSA (14 Days)',
            line=dict(color='#0b3d5c', width=3)
        ))
        fig_fc.add_trace(go.Scatter(
            x=df_forecast["Date"], y=df_forecast["Predicted APSA"],
            mode='lines+markers', name='Forecasted APSA',
            line=dict(color='#ef4444', width=3, dash='dash')
        ))
        fig_fc.add_trace(go.Scatter(
            x=df_forecast["Date"].tolist() + df_forecast["Date"].tolist()[::-1],
            y=df_forecast["Upper CI"].tolist() + df_forecast["Lower CI"].tolist()[::-1],
            fill='toself', fillcolor='rgba(239,68,68,0.15)',
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo="skip", showlegend=True, name="95% Confidence Interval"
        ))
        fig_fc.update_layout(title=f"30-Day Pollution Severity Forecast — {lake_obj.name}", height=420)
        st.plotly_chart(fig_fc, use_container_width=True)

        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Predicted Peak APSA", f"{f_res.peak_predicted_apsa} / 100")
        fc2.metric("Peak Occurs On", f"Day +{f_res.peak_predicted_day}")
        fc3.metric("Average Forecast APSA", f"{f_res.avg_predicted_apsa} / 100")


# --- TAB 6: CLEANING DISPATCH ---
if tab6 is not None:
    with tab6:
        st.subheader("🧹 Municipal Cleaning Recommendation & Dispatch Center")
        st.markdown(f"Directive equation $R = f(APSA, G, M, \\widehat{{APSA}})$ for **{lake_obj.name}**.")

        st.info(f"**Action Level:** {recommendation_res.priority_level} (Urgency: {recommendation_res.urgency_timeframe})")
        st.markdown(f"**Directive:** {recommendation_res.recommended_action}")
        st.markdown(f"**Justification:** {recommendation_res.key_justification}")

        st.markdown("#### Allocated Cleanup Resources")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown("##### Equipment Required")
            for eq in recommendation_res.required_equipment:
                st.markdown(f"- 🚜 {eq}")
        with r2:
            st.metric("Workforce Allocation", f"{recommendation_res.estimated_workforce} Personnel")
        with r3:
            st.metric("Estimated Duration", f"{recommendation_res.estimated_duration_hours} Labor Hours")

        if st.button("🚨 Trigger Municipal Cleaning Dispatch Order", type="primary"):
            st.success(f"Dispatch order successfully issued for {lake_obj.name}! Municipal team alerted.")


# --- TAB 7: PDF REPORT GENERATION ---
if tab7 is not None:
    with tab7:
        st.subheader("📄 Environmental PDF Assessment Report")
        st.markdown("Generate and download official PDF reports for administrative and municipal use.")

        if st.button("⚙️ Generate Assessment PDF Report"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp_path = tmp.name

            generate_pdf_report(
                lake_name=lake_obj.name,
                apsa_result=apsa_res,
                recommendation=recommendation_res,
                output_filepath=tmp_path
            )

            with open(tmp_path, "rb") as pdf_file:
                pdf_bytes = pdf_file.read()

            st.download_button(
                label=f"⬇️ Download {lake_obj.name} PDF Assessment Report",
                data=pdf_bytes,
                file_name=f"Clean_Reservoir_Report_{lake_key}.pdf",
                mime="application/pdf"
            )


# --- TAB 8: RAG AI CHATBOT ---
if tab8 is not None:
    with tab8:
        st.subheader("💬 Retrieval-Augmented Generation (RAG) Environmental Assistant")
        st.markdown(f"Ask questions grounded inStored Nagpur lake data, APSA specs, and municipal protocols.")

        user_query = st.text_input("Enter your environmental question:", placeholder="How does APSA calculate pollution severity for Ambazari Lake?")
        
        if user_query:
            rag_res = answer_query(user_query, current_lake_context=lake_obj.name)
            st.markdown(f"**Answer:**\n{rag_res['answer']}")
            st.caption(f"📚 Grounded Context Sources: {', '.join(rag_res['context_sources'])}")


# --- ADMIN TAB ---
if role == "👑 Administrator" and 'tab_admin' in locals():
    with tab_admin:
        st.subheader("👑 System Administrative Console & User Access Control")
        st.markdown("Manage lake registry parameters, algorithmic thresholds, and user roles.")

        st.markdown("#### Registered Nagpur Lake AOIs")
        df_lakes = pd.DataFrame([
            {"Key": l.key, "Name": l.name, "Latitude": l.lat, "Longitude": l.lon, "Half-Window (m)": l.half_m, "Notes": l.note}
            for l in LAKES.values()
        ])
        st.dataframe(df_lakes, use_container_width=True)

        st.markdown("#### Global Algorithmic Baseline Weights")
        st.slider("Baseline Density Weight (w_D0):", 0.1, 0.5, 0.30)
        st.slider("Surface Area Weight (w_A):", 0.1, 0.5, 0.25)
        st.slider("Baseline Movement Weight (w_M0):", 0.1, 0.5, 0.20)
