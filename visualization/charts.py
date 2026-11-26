"""
Chart Generators for Model Evaluation, Performance Comparison, and Risk Assessment.
Uses Plotly for interactive web display.
"""

from typing import Dict, List, Any
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from config import CLASSES

def create_confusion_matrix_chart(cm: List[List[int]], classes: List[str] = CLASSES) -> go.Figure:
    """Generate interactive heatmap for confusion matrix."""
    cm_arr = np.array(cm)
    text_labels = [[f"{val}" for val in row] for row in cm_arr]

    fig = go.Figure(data=go.Heatmap(
        z=cm_arr,
        x=classes,
        y=classes,
        text=text_labels,
        texttemplate="%{text}",
        textfont=dict(size=14, color="white"),
        colorscale="Blues",
        colorbar=dict(title="Sample Count")
    ))

    fig.update_layout(
        title="Confusion Matrix (Multi-Class Evaluation)",
        xaxis_title="Predicted Class",
        yaxis_title="True Ground Truth Class",
        height=400,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def create_model_comparison_bar_chart(metrics_summary: Dict[str, Any]) -> go.Figure:
    """Generate grouped bar chart comparing GNN against baseline ML models."""
    models_data = metrics_summary.get("models", {})
    model_names = list(models_data.keys())

    accuracies = [models_data[m]["accuracy"] * 100 for m in model_names]
    macro_f1s = [models_data[m]["macro_f1"] * 100 for m in model_names]
    recalls = [models_data[m]["macro_recall"] * 100 for m in model_names]

    fig = go.Figure(data=[
        go.Bar(name="Accuracy (%)", x=model_names, y=accuracies, marker_color="#1D3557"),
        go.Bar(name="Macro F1-Score (%)", x=model_names, y=macro_f1s, marker_color="#457B9D"),
        go.Bar(name="Macro Recall (%)", x=model_names, y=recalls, marker_color="#A8DADC")
    ])

    fig.update_layout(
        title="Model Benchmark: GNN (Jumping Knowledge) vs Baseline Classifiers",
        barmode="group",
        yaxis=dict(title="Percentage (%)", range=[0, 105]),
        xaxis_title="Model Architecture",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

def create_risk_gauge(risk_score: float) -> go.Figure:
    """Generate risk gauge indicator for application triage."""
    risk_pct = risk_score * 100

    if risk_score < 0.30:
        bar_color = "#2A9D8F"
    elif risk_score < 0.65:
        bar_color = "#E9C46A"
    else:
        bar_color = "#E63946"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_pct,
        title=dict(text="Marketplace Threat Risk Score (%)", font=dict(size=15)),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color=bar_color),
            steps=[
                dict(range=[0, 30], color="#D8F3DC"),
                dict(range=[30, 65], color="#FFF3B0"),
                dict(range=[65, 100], color="#FFD6D6")
            ],
            threshold=dict(
                line=dict(color="red", width=4),
                thickness=0.75,
                value=65
            )
        )
    ))

    fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
    return fig

def create_category_pie_chart(category_distribution: Dict[str, int]) -> go.Figure:
    """Generate pie chart for API category breakdown."""
    labels = list(category_distribution.keys())
    values = list(category_distribution.values())

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.4,
        marker=dict(colors=[
            "#E63946" if "CRYPTO" in l else
            "#F4A261" if "FILE" in l else
            "#D62246" if "LOCK" in l else
            "#457B9D" if "NET" in l else
            "#9B5DE5" if "EVASION" in l else
            "#2A9D8F" for l in labels
        ])
    )])

    fig.update_layout(
        title="Extracted API Behavioral Domain Distribution",
        height=320,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig
