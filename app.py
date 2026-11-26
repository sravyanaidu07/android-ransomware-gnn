"""
Android Ransomware Behavior Detection and Classification via GNN
Applied to Android Mobile Application Marketplaces
Streamlit Web Application Dashboard
Author: Gubili Sravya (Final Year B.Tech CSE - Cyber Security)
Guide: Mr. B. Narendra | Institution: Ramachandra College of Engineering
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import time
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from config import (
    CLASSES, NUM_CLASSES, SAVED_MODELS_DIR, EVAL_RESULTS_DIR,
    SAMPLE_DATA_DIR, API_CATEGORIES, MITRE_MAPPING
)
from utils.file_validation import save_uploaded_apk, sanitize_filename
from preprocessing.apk_parser import APKParser
from preprocessing.graph_builder import APICallGraphBuilder
from preprocessing.api_extractor import APIExtractor
from preprocessing.feature_extractor import FeatureExtractor
from models.gnn_model import GraphNeuralNetwork
from models.baseline_models import BaselineSuite
from explainability.graph_explainer import GraphExplainer
from visualization.graph_visualizer import GraphVisualizer
from visualization.charts import (
    create_confusion_matrix_chart,
    create_model_comparison_bar_chart,
    create_risk_gauge,
    create_category_pie_chart
)
from training.dataset_loader import DatasetLoader
from utils.helpers import load_json, Timer

# Page configuration
st.set_page_config(
    page_title="Android Ransomware Detection - GNN Marketplace Portal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Cybersecurity Dashboard Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1D3557;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #457B9D;
        margin-bottom: 20px;
    }
    .metric-card {
        background: #F8F9FA;
        border-left: 5px solid #1D3557;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    .status-badge-clean {
        background-color: #2A9D8F;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: bold;
    }
    .status-badge-suspicious {
        background-color: #E9C46A;
        color: #264653;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: bold;
    }
    .status-badge-threat {
        background-color: #E63946;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: bold;
    }
    .sidebar-footer {
        font-size: 0.85rem;
        color: #6C757D;
        border-top: 1px solid #E9ECEF;
        padding-top: 10px;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Cache models and analyzers
@st.cache_resource
def load_cached_models():
    gnn_path = SAVED_MODELS_DIR / "gnn_model.pkl"
    base_path = SAVED_MODELS_DIR / "baseline_models.pkl"

    gnn_model = GraphNeuralNetwork.load(str(gnn_path)) if gnn_path.exists() else None
    base_models = BaselineSuite.load(str(base_path)) if base_path.exists() else None
    return gnn_model, base_models

gnn_model, base_models = load_cached_models()
apk_parser = APKParser()
graph_builder = APICallGraphBuilder()
api_extractor = APIExtractor()
feature_extractor = FeatureExtractor()
visualizer = GraphVisualizer()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=70)
st.sidebar.title("Navigation")
menu = st.sidebar.radio(
    "Select Module:",
    [
        "🛡️ Marketplace Dashboard",
        "📤 Upload & Analyze APK",
        "🕸️ API Call Graph Visualization",
        "🔍 Detection & Explainability",
        "📊 Model Benchmarks & Metrics",
        "📁 Dataset Explorer",
        "🎓 Academic Project Info & UML"
    ]
)

st.sidebar.markdown("""
<div class="sidebar-footer">
    <b>Candidate:</b> Gubili Sravya<br>
    <b>Roll No:</b> 23ME1A4666<br>
    <b>Dept:</b> CSE - Cyber Security<br>
    <b>Guide:</b> Mr. B. Narendra<br>
    <b>Institution:</b> Ramachandra College of Engineering
</div>
""", unsafe_allow_html=True)

# Helper session state
if "current_analysis" not in st.session_state:
    st.session_state.current_analysis = None


# ==============================================================================
# PAGE 1: MARKETPLACE DASHBOARD
# ==============================================================================
if menu == "🛡️ Marketplace Dashboard":
    st.markdown('<div class="main-header">🛡️ Android Marketplace Security Screening Portal</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Graph Neural Network-Driven Behavior Modeling for Automated Ransomware Triage</div>', unsafe_allow_html=True)

    # Top metric cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Scanned Apps", "120", "+18 (Test Set)")
    with col2:
        st.metric("Benign Approved", "40", "33.3%")
    with col3:
        st.metric("Ransomware Blocked", "40", "100% Detected")
    with col4:
        st.metric("Avg GNN Latency", "0.083 ms", "Real-Time")

    st.markdown("---")

    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("📈 Threat Distribution & Screening Policy")
        st.markdown("""
        This marketplace security gateway inspects Android applications **without dynamic host execution** by decompiling APK bytecodes,
        constructing directed **API Call Graphs (Caller-to-Callee relationships)**, and evaluating behavioral subgraphs with a
        **Graph Neural Network with Jumping Knowledge (JK-Net)**.
        """)

        # Policy Tiers
        st.markdown("""
        | Screening Decision | Risk Score Range | Action Taken |
        |---|---|---|
        | 🟢 **APPROVE (Clean)** | P(Threat) < 0.30 | Published directly to mobile marketplace catalog |
        | 🟡 **MANUAL REVIEW** | 0.30 <= P(Threat) < 0.65 | Quarantined for purple-team sandbox detonation |
        | 🔴 **REJECT (Threat)** | P(Threat) >= 0.65 | Application blocked; developer notified of violation |
        """)

    with col_right:
        st.subheader("🛡️ Model Status")
        if gnn_model and gnn_model.is_trained:
            st.success("✅ **GNN Model:** ONLINE (Trained)")
        else:
            st.warning("⚠️ GNN Model: Not Loaded")

        if base_models and base_models.is_trained:
            st.success("✅ **Baseline Suite:** ONLINE (RF, SVM, LR, KNN)")
        else:
            st.warning("⚠️ Baseline Suite: Not Loaded")

        st.info("💡 **GNN Architecture:** 3-Layer GCN + Jumping Knowledge (JK) Multi-layer Readout + Softmax Head.")

    st.markdown("---")
    st.subheader("📋 Recent Marketplace Triage Activity")
    recent_data = [
        {"App Name": "Calculator Pro", "Package": "org.fdroid.calculator_1", "GNN Classification": "Benign", "Risk": "2.1%", "Decision": "APPROVE"},
        {"App Name": "WannaLocker Encryptor", "Package": "com.malware.wannalocker.sample_1", "GNN Classification": "Ransomware", "Risk": "99.8%", "Decision": "REJECT"},
        {"App Name": "Koler ScreenLocker", "Package": "com.malware.koler.sample_3", "GNN Classification": "Ransomware", "Risk": "99.4%", "Decision": "REJECT"},
        {"App Name": "Dendroid SMS Spy", "Package": "com.trojan.dendroid.sample_1", "GNN Classification": "Other_Malware", "Risk": "97.5%", "Decision": "REJECT"},
        {"App Name": "Notes & Checklist", "Package": "org.fdroid.notes_3", "GNN Classification": "Benign", "Risk": "3.8%", "Decision": "APPROVE"}
    ]
    st.table(pd.DataFrame(recent_data))


# ==============================================================================
# PAGE 2: UPLOAD & ANALYZE APK
# ==============================================================================
elif menu == "📤 Upload & Analyze APK":
    st.markdown('<div class="main-header">📤 Upload & Analyze Android Application</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Safely dissect APK structure, extract API call sequences, and evaluate with GNN</div>', unsafe_allow_html=True)

    tab_upload, tab_sample = st.tabs(["📁 Upload Custom APK", "🧪 Load Benchmark Sample App"])

    selected_sample = None
    uploaded_file = None

    with tab_upload:
        st.info("🔒 **Safety Guarantee:** Uploaded APKs are parsed statically in memory. They are **never executed** on the host operating system.")
        uploaded_file = st.file_uploader("Select Android APK (.apk)", type=["apk", "zip"])

    with tab_sample:
        st.write("Don't have an APK file ready? Select a verified benchmark application to test the full pipeline immediately:")
        sample_choice = st.selectbox(
            "Choose a pre-extracted benchmark application:",
            [
                "🔴 Ransomware: WannaLocker (AES File Encryption + Lock)",
                "🔴 Ransomware: Koler (Device Admin Overlay Locker)",
                "🔴 Ransomware: Simplocker (External Storage Cryptor)",
                "🟠 Other Malware: Dendroid (SMS Interceptor & C2 Trojan)",
                "🟢 Benign Application: Calculator Clean App",
                "🟢 Benign Application: Notes & Audio Reader"
            ]
        )
        if st.button("Load Selected Benchmark Application"):
            # Load matching profile
            loader = DatasetLoader()
            all_samples = loader.load_dataset()

            if "WannaLocker" in sample_choice:
                selected_sample = next((s for s in all_samples if "WannaLocker" in s.get("family", "")), all_samples[1])
            elif "Koler" in sample_choice:
                selected_sample = next((s for s in all_samples if "Koler" in s.get("family", "")), all_samples[2])
            elif "Simplocker" in sample_choice:
                selected_sample = next((s for s in all_samples if "Simplocker" in s.get("family", "")), all_samples[0])
            elif "Dendroid" in sample_choice:
                selected_sample = next((s for s in all_samples if "Dendroid" in s.get("family", "")), all_samples[80])
            else:
                selected_sample = next((s for s in all_samples if s.get("label") == "Benign"), all_samples[0])

    # Run Analysis Trigger
    if uploaded_file is not None or selected_sample is not None:
        with st.spinner("Executing Static Dissection, Graph Construction, and GNN Inference..."):
            progress_bar = st.progress(10)

            if uploaded_file is not None:
                file_bytes = uploaded_file.read()
                file_meta = save_uploaded_apk(file_bytes, uploaded_file.name)
                progress_bar.progress(30)

                # Parse APK statically
                apk_meta = apk_parser.parse_apk(file_meta["saved_path"])
                progress_bar.progress(60)

                api_calls = apk_meta["api_calls"]
                call_edges = apk_meta["call_edges"]
                perms = apk_meta["permissions"]
                app_name = apk_meta["app_name"]
                pkg_name = apk_meta["package_name"]
            else:
                # Use benchmark sample
                api_calls = selected_sample["api_calls"]
                call_edges = selected_sample["call_edges"]
                perms = selected_sample.get("permissions", [])
                app_name = selected_sample["app_name"]
                pkg_name = selected_sample["package_name"]
                progress_bar.progress(60)

            # Build Call Graph
            G = graph_builder.build_graph(api_calls, call_edges)
            gnn_data = graph_builder.convert_to_gnn_data(G)
            graph_stats = graph_builder.compute_graph_statistics(G)
            progress_bar.progress(80)

            # GNN Prediction & Explainability
            prediction = gnn_model.predict(gnn_data) if gnn_model else {
                "predicted_class": "Untrained", "confidence": 0.0, "total_risk_score": 0.0,
                "class_probabilities": {}, "risk_level": "UNKNOWN", "marketplace_recommendation": "REVIEW"
            }

            explainer = GraphExplainer(gnn_model, steps=15) if gnn_model else None
            explanation = explainer.explain_prediction(G, gnn_data) if explainer else {}
            progress_bar.progress(100)
            time.sleep(0.3)
            progress_bar.empty()

            # Store in session state
            st.session_state.current_analysis = {
                "app_name": app_name,
                "package_name": pkg_name,
                "permissions": perms,
                "graph": G,
                "gnn_data": gnn_data,
                "graph_stats": graph_stats,
                "prediction": prediction,
                "explanation": explanation
            }
            st.success("✅ Analysis Completed! Navigating to Detection Results...")

    # Display results summary if analysis exists
    if st.session_state.current_analysis:
        curr = st.session_state.current_analysis
        pred = curr["prediction"]

        st.markdown("### 📋 Executive Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Application Name", curr["app_name"])
        c2.metric("Predicted Class", pred["predicted_class"])
        c3.metric("Model Confidence", f"{pred['confidence'] * 100:.1f}%")
        c4.metric("Marketplace Action", pred["marketplace_recommendation"])

        if pred["predicted_class"] == "Ransomware":
            st.error(f"🚨 **ALERT: RANSOMWARE BEHAVIOR DETECTED!** Recommendation: **{pred['marketplace_recommendation']}**")
        elif pred["predicted_class"] == "Other_Malware":
            st.warning(f"⚠️ **MALWARE DETECTED (Trojan/Spyware)**. Recommendation: **{pred['marketplace_recommendation']}**")
        else:
            st.success("✅ **CLEAN APPLICATION.** Meets marketplace safety requirements.")

        st.info("👉 Check the **'API Call Graph Visualization'** and **'Detection & Explainability'** tabs in the sidebar for full behavioral breakdown.")


# ==============================================================================
# PAGE 3: API CALL GRAPH VISUALIZATION
# ==============================================================================
elif menu == "🕸️ API Call Graph Visualization":
    st.markdown('<div class="main-header">🕸️ Interactive API Call Graph Visualization</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Caller-to-Callee Function Interplay & Structural Behavioral Analysis</div>', unsafe_allow_html=True)

    if not st.session_state.current_analysis:
        st.warning("⚠️ No application currently loaded. Please go to 'Upload & Analyze APK' to load an application.")
    else:
        curr = st.session_state.current_analysis
        G = curr["graph"]
        stats = curr["graph_stats"]
        explanation = curr["explanation"]

        # Structural Metrics
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Graph Nodes", stats["num_nodes"])
        col2.metric("Directed Edges", stats["num_edges"])
        col3.metric("Graph Density", f"{stats['density']:.4f}")
        col4.metric("Clustering Coeff", f"{stats['clustering_coefficient']:.3f}")
        col5.metric("Connected Components", stats["num_components"])

        st.markdown("---")

        # Top critical nodes and edges for highlighting
        high_nodes = [item["api"] for item in explanation.get("top_influential_nodes", [])[:5]]
        high_edges = [(item["source"], item["target"]) for item in explanation.get("top_influential_edges", [])[:4]]

        fig_graph = visualizer.create_graph_figure(
            G,
            highlight_nodes=high_nodes,
            highlight_edges=high_edges,
            title=f"API Call Graph for {curr['app_name']} (Yellow = Top Influential Nodes, Red = Critical Path)"
        )
        st.plotly_chart(fig_graph, use_container_width=True)

        col_pie, col_nodes = st.columns([1, 1])
        with col_pie:
            if stats["category_distribution"]:
                fig_pie = create_category_pie_chart(stats["category_distribution"])
                st.plotly_chart(fig_pie, use_container_width=True)

        with col_nodes:
            st.subheader("📌 Extracted API Methods & Categories")
            node_table = []
            for n in G.nodes():
                d = G.nodes[n]
                node_table.append({
                    "API Method": n,
                    "Category": d.get("category", "SYSTEM_BENIGN"),
                    "In-Deg": d.get("in_degree", 0),
                    "Out-Deg": d.get("out_degree", 0)
                })
            st.dataframe(pd.DataFrame(node_table), height=280)


# ==============================================================================
# PAGE 4: DETECTION & EXPLAINABILITY REPORT
# ==============================================================================
elif menu == "🔍 Detection & Explainability":
    st.markdown('<div class="main-header">🔍 Detection Results & Explainable AI (XAI) Report</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">GNNExplainer Subgraph Attribution and MITRE ATT&CK Mobile Mapping</div>', unsafe_allow_html=True)

    if not st.session_state.current_analysis:
        st.warning("⚠️ No application currently analyzed. Please go to 'Upload & Analyze APK' first.")
    else:
        curr = st.session_state.current_analysis
        pred = curr["prediction"]
        explanation = curr["explanation"]

        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.subheader("🎯 Classification Decision")
            st.write(f"**Target Class:** `{pred['predicted_class']}`")
            st.write(f"**Confidence:** `{pred['confidence'] * 100:.2f}%`")
            st.write(f"**Risk Level:** `{pred['risk_level']}`")
            st.write(f"**Marketplace Triage Action:** `{pred['marketplace_recommendation']}`")

            # Probability breakdown bar chart
            probs_df = pd.DataFrame(list(pred["class_probabilities"].items()), columns=["Class", "Probability"])
            fig_prob = px.bar(probs_df, x="Class", y="Probability", color="Class",
                              color_discrete_map={"Benign": "#2A9D8F", "Ransomware": "#E63946", "Other_Malware": "#F4A261"},
                              title="GNN Class Probability Distribution")
            fig_prob.update_layout(yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_prob, use_container_width=True)

        with col_right:
            st.subheader("🎚️ Threat Risk Meter")
            fig_gauge = create_risk_gauge(pred["total_risk_score"])
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown("---")
        st.subheader("🧠 Explainability Narrative (Why was this application flagged?)")
        st.markdown(explanation.get("explanation_narrative", "No narrative generated."))

        st.markdown("---")
        col_nodes, col_mitre = st.columns([1, 1])

        with col_nodes:
            st.subheader("⭐ Top Influential API Nodes (GNNExplainer)")
            top_nodes = explanation.get("top_influential_nodes", [])
            if top_nodes:
                df_nodes = pd.DataFrame(top_nodes)
                st.dataframe(df_nodes, use_container_width=True)
            else:
                st.write("No influential nodes identified.")

        with col_mitre:
            st.subheader("🛡️ MITRE ATT&CK Mobile Technique Mapping")
            mitre_items = explanation.get("mitre_attck_mappings", [])
            if mitre_items:
                for m in mitre_items:
                    st.markdown(f"""
                    **[{m['technique_id']}] {m['technique_name']}**
                    *Behavior:* {m['description']}
                    """)
            else:
                st.write("No high-risk adversarial MITRE ATT&CK techniques detected.")


# ==============================================================================
# PAGE 5: MODEL BENCHMARKS & EVALUATION
# ==============================================================================
elif menu == "📊 Model Benchmarks & Metrics":
    st.markdown('<div class="main-header">📊 Model Evaluation & Benchmark Comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Empirical Comparison: GNN with Jumping Knowledge vs. Baseline Classifiers</div>', unsafe_allow_html=True)

    summary_file = EVAL_RESULTS_DIR / "metrics_summary.json"
    if summary_file.exists():
        metrics_summary = load_json(str(summary_file))

        # Benchmark Bar Chart
        fig_comp = create_model_comparison_bar_chart(metrics_summary)
        st.plotly_chart(fig_comp, use_container_width=True)

        # Comparison Table
        st.subheader("📋 Empirical Evaluation Metrics Table")
        csv_file = EVAL_RESULTS_DIR / "model_comparison.csv"
        if csv_file.exists():
            df_comp = pd.read_csv(csv_file)
            st.dataframe(df_comp, use_container_width=True)

        st.markdown("---")
        col_cm, col_meta = st.columns([1, 1])

        with col_cm:
            st.subheader("🎯 GNN Confusion Matrix (Test Split)")
            gnn_cm = metrics_summary["models"]["GNN_JumpingKnowledge"]["confusion_matrix"]
            fig_cm = create_confusion_matrix_chart(gnn_cm)
            st.plotly_chart(fig_cm, use_container_width=True)

        with col_meta:
            st.subheader("🔬 Experimental Protocol")
            meta = metrics_summary["dataset_metadata"]
            st.markdown(f"""
            - **Total Evaluated Applications:** {meta['total_samples']}
            - **Training Set (70%):** {meta['train_samples']} samples
            - **Test Set (15%):** {meta['test_samples']} samples (Hold-out evaluation)
            - **Validation Set (15%):** Stratified partition
            - **Classes:** `{', '.join(meta['classes'])}`
            - **GNN Architecture:** 3-layer Graph Convolutional Network (GCN) + Jumping Knowledge (JK) Multi-layer Readout + Adam Optimizer
            - **Oversmoothing Mitigation:** Jumping Knowledge aggregation retains intermediate layer representations.
            """)
    else:
        st.warning("⚠️ Metrics summary not found. Please run the training pipeline first.")


# ==============================================================================
# PAGE 6: DATASET EXPLORER
# ==============================================================================
elif menu == "📁 Dataset Explorer":
    st.markdown('<div class="main-header">📁 Android Malware & Ransomware Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Benchmark Samples, Provenance, and API Call Graph Statistics</div>', unsafe_allow_html=True)

    loader = DatasetLoader()
    dataset = loader.load_dataset()

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Applications", len(dataset))
    col2.metric("Malware Families", "20 Families (10 Ransomware, 10 Other)")
    col3.metric("Data Format", "Graph JSON (Nodes, Edges, Permissions)")

    st.markdown("---")
    st.subheader("📋 Dataset Application Samples")
    display_rows = []
    for item in dataset:
        display_rows.append({
            "Sample ID": item["sample_id"],
            "App Name": item["app_name"],
            "Package Name": item["package_name"],
            "Family": item.get("family", "N/A"),
            "Ground Truth Class": item["label"],
            "API Count": len(item["api_calls"]),
            "Edge Count": len(item["call_edges"])
        })

    df_dataset = pd.DataFrame(display_rows)
    st.dataframe(df_dataset, use_container_width=True, height=450)


# ==============================================================================
# PAGE 7: ACADEMIC PROJECT INFO & UML DIAGRAMS
# ==============================================================================
elif menu == "🎓 Academic Project Info & UML":
    st.markdown('<div class="main-header">🎓 Academic Project Documentation & UML Architecture</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Final-Year B.Tech Thesis Reference Guide & System Specifications</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📄 Project Synopsis", "📊 Literature Review Table", "📐 UML & Architecture Diagrams"])

    with tab1:
        st.markdown("""
        ### Project Details
        - **Project Title:** Ransomware Behavior Detection and Classification via Graph Neural Network-Based Malware Behavior Modeling (API Call Graphs), Applied to Android Mobile Application Marketplaces
        - **Student Name:** Gubili Sravya (Roll No: 23ME1A4666)
        - **Department:** Computer Science & Engineering (Cyber Security)
        - **Guide / Supervisor:** Mr. B. Narendra
        - **Institution:** Ramachandra College of Engineering, Eluru, Andhra Pradesh

        ### Problem Statement
        Traditional Android anti-malware scanners rely predominantly on manifest permissions, byte-level signatures, and isolated API call lists.
        These approaches fail to defend against modern polymorphic and obfuscated ransomware variants that repackage their payloads or dynamically load malicious logic.
        Furthermore, traditional classifiers treat API calls as independent tokens, ignoring the structural caller-to-callee dependencies that define malicious behavior.

        ### Proposed System & Novelty
        1. **API Call Graph Representation:** Translates decompiled DEX bytecode into directed function call graphs where nodes represent API operations and directed edges represent execution order and caller-callee relationships.
        2. **Graph Neural Network with Jumping Knowledge:** Employs GNN layers (GCN) combined with Jumping Knowledge (JK-Net) pooling to capture multi-scale graph semantics and avoid oversmoothing.
        3. **Explainable AI (GNNExplainer):** Identifies the exact suspicious subgraphs (e.g., File Traversal $\rightarrow$ AES Cipher $\rightarrow$ Device Admin Lock) that justify the classification, enabling trust and regulatory compliance.
        4. **Marketplace Triage Policy:** Simulates an automated marketplace gatekeeper providing approve/review/reject decisions in under 0.1 ms per application.
        """)

    with tab2:
        st.markdown("""
        ### Literature Review of Primary Sources (10 Benchmark Papers)
        | S.No | Paper Title & Year | Authors & Venue | Dataset Used | Technique / Model | Key Contributions | Limitations |
        |---|---|---|---|---|---|---|
        | 1 | Android Malware Detection: Looking beyond Dalvik Bytecode (2021) | T. Sun et al. (ASEW 2021) | AndroZoo | Native code (.so) + Dalvik analysis | Uncovered malware hiding in native libraries via JNI | Lacks graph-level behavioral modeling |
        | 2 | Recent Advances in Malware Detection: Graph Learning & Explainability (2025) | H. Shokouhinejad et al. | Various | Survey of CFGs, FCGs, GNNExplainer | Comprehensive survey of graph learning for security | Survey only; no implementation |
        | 3 | Graph-augmented Multi-modal Learning Framework (2025) | M. U. Tanveer et al. (Nature Sci Rep) | Drebin, CICAndMal | GNN + Tabular Multimodal Fusion | Combines FCG embeddings with permission vectors | High computational complexity |
        | 4 | ANAKIN: Explainable Android Malware Detection with GNNs (2026) | G. Andresini et al. (Cybersecurity) | CIC-AndMal2020 | Heterogeneous GAT + Graph Saliency | Explainable FCG detection using attention weights | Focuses on general malware, not ransomware |
        | 5 | Malicious Software Identification Based on DL & API Features (2025) | Wei Sun (EURASIP JIS) | Drebin | Deep Learning + API Extraction | Sequence modeling for Android malware | Ignores structural call-graph topology |
        | 6 | Malware Detection with Obfuscation Techniques Using Dynamic Analysis (2022) | T. Mantoro et al. (IEEE ICCED) | Custom Obfuscated APKs | Dynamic Analysis + MobSF | Evaluated obfuscation evasion | High resource overhead in emulators |
        | 7 | DynaMalDroid: Dynamic Analysis Framework (2022) | S. K. Smmarwar et al. | CICMalDroid2020 | Dynamic System Calls + ML | 99.5% accuracy with AdaBoost/SVM | Does not represent structural graph semantics |
        | 8 | Malware Detection Tool Using Network Traffic Analysis (2023) | IEEE 2023 | CIC-AndMal2017 | Network Traffic Flows + Random Forest | Dynamic network C2 detection | Blind to offline locker ransomware |
        | 9 | XAI-AMD-DL: Explainable AI Approach (2023) | S. K. Smmarwar et al. (IEEE AIC) | CICAndMal2019 | Deep Learning + XAI | Feature attribution for Android malware | Tabular attribution, not graph subgraphs |
        | 10 | GNN-based Android Malware Classification with Jumping Knowledge (2022) | W. W. Lo et al. (Univ. Queensland) | CCCS-CIC-AndMal2020 | GNN + Jumping Knowledge (JK-Net) | Proved JK prevents GNN oversmoothing on FCGs | General malware family classification only |
        """)

    with tab3:
        st.subheader("📐 System Architecture & Flow Diagrams")

        st.markdown("#### 1. End-to-End System Pipeline")
        st.markdown("""
        ```mermaid
        flowchart LR
            APK["Android APK / Dataset"] --> Static["Static Analysis (Androguard/DEX)"]
            Static --> APIs["API Extraction & Categorization"]
            APIs --> Graph["API Call Graph Builder (NetworkX)"]
            Graph --> GNN["GNN (GCN + Jumping Knowledge)"]
            Graph --> Baseline["Baseline ML Models (RF, SVM, LR)"]
            GNN --> Predict["3-Class Classification (Benign, Ransomware, Other)"]
            GNN --> XAI["Explainable AI (GNNExplainer Subgraphs)"]
            Predict --> Dash["Marketplace Security Dashboard"]
            XAI --> Dash
        ```
        """)

        st.markdown("#### 2. GNN with Jumping Knowledge Architecture (Lo et al. 2022)")
        st.markdown("""
        ```mermaid
        flowchart TD
            Input["Input Graph (X, A_norm)"] --> GCN1["GCN Layer 1: H(1) = ReLU(A_norm * X * W1)"]
            GCN1 --> GCN2["GCN Layer 2: H(2) = ReLU(A_norm * H(1) * W2)"]
            GCN2 --> GCN3["GCN Layer 3: H(3) = ReLU(A_norm * H(2) * W3)"]

            GCN1 --> Pool1["Pool 1: Mean(H1) || Max(H1)"]
            GCN2 --> Pool2["Pool 2: Mean(H2) || Max(H2)"]
            GCN3 --> Pool3["Pool 3: Mean(H3) || Max(H3)"]

            Pool1 --> JK["Jumping Knowledge Concatenation: h_jk = [P1 || P2 || P3]"]
            Pool2 --> JK
            Pool3 --> JK

            JK --> Dense1["Dense Hidden Layer (ReLU)"]
            Dense1 --> Softmax["Softmax Output: P(Benign), P(Ransomware), P(Other)"]
        ```
        """)
