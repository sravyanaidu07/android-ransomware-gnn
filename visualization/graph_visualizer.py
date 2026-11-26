from typing import Tuple, List, Optional
"""
Interactive Graph Visualizer for Android API Call Graphs.
Generates responsive Plotly network diagrams with category color-coding and GNNExplainer path highlighting.
"""

from typing import Dict, List, Any, Optional
import networkx as nx
import plotly.graph_objects as go

from config import API_CATEGORIES

# Visual Color Scheme for API Behavioral Domains
CATEGORY_COLORS = {
    "CRYPTO": "#E63946",            # Red
    "FILE_IO": "#F4A261",           # Orange
    "DEVICE_ADMIN_LOCK": "#D62246", # Crimson / Dark Red
    "NETWORK_C2": "#457B9D",        # Steel Blue
    "PROCESS_EVASION": "#9B5DE5",   # Purple
    "TELEPHONY_SMS": "#F15BB5",     # Pink
    "SYSTEM_BENIGN": "#2A9D8F"      # Teal / Green
}

class GraphVisualizer:
    """Renders interactive Plotly visual representations of API Call Graphs."""

    def __init__(self):
        self.colors = CATEGORY_COLORS

    def create_graph_figure(
        self,
        G: nx.DiGraph,
        highlight_nodes: Optional[List[str]] = None,
        highlight_edges: Optional[List[Tuple[str, str]]] = None,
        title: str = "Android API Call Graph (Caller-Callee Structure)"
    ) -> go.Figure:
        """
        Create a Plotly figure rendering the directed NetworkX graph.
        Positions nodes using spring layout.
        Highlights critical nodes and edges identified by GNNExplainer.
        """
        if G.number_of_nodes() == 0:
            fig = go.Figure()
            fig.add_annotation(
                text="Empty Call Graph (No API calls extracted)",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color="#888888")
            )
            return fig

        highlight_nodes = highlight_nodes or []
        highlight_edges = highlight_edges or []

        # Generate 2D coordinates using Fruchterman-Reingold / Spring layout
        pos = nx.spring_layout(G, seed=42, k=0.5, iterations=50)

        # 1. Edge Traces
        normal_edge_x, normal_edge_y = [], []
        highlight_edge_x, highlight_edge_y = [], []

        for u, v in G.edges():
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            if (u, v) in highlight_edges or (v, u) in highlight_edges:
                highlight_edge_x.extend([x0, x1, None])
                highlight_edge_y.extend([y0, y1, None])
            else:
                normal_edge_x.extend([x0, x1, None])
                normal_edge_y.extend([y0, y1, None])

        normal_edges_trace = go.Scatter(
            x=normal_edge_x, y=normal_edge_y,
            line=dict(width=1.0, color="#CCCCCC"),
            hoverinfo="none",
            mode="lines",
            name="API Call Edges"
        )

        highlight_edges_trace = go.Scatter(
            x=highlight_edge_x, y=highlight_edge_y,
            line=dict(width=3.5, color="#E63946"),
            hoverinfo="none",
            mode="lines",
            name="Critical Ransomware Path (GNNExplainer)"
        )

        # 2. Node Traces
        node_x, node_y = [], []
        node_colors, node_sizes, node_borders = [], [], []
        node_hover_texts = []
        node_labels = []

        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)

            d = G.nodes[node]
            category = d.get("category", "SYSTEM_BENIGN")
            base_color = self.colors.get(category, "#888888")
            short_name = node.split(".")[-1]
            node_labels.append(short_name)

            # Node size based on degree and highlighting
            deg = G.degree(node)
            is_highlighted = node in highlight_nodes
            size = 18 + min(deg * 2, 20)
            if is_highlighted:
                size += 10
                border_color = "#FFD166"
                border_width = 3
            else:
                border_color = "#333333"
                border_width = 1

            node_colors.append(base_color)
            node_sizes.append(size)
            node_borders.append(border_color)

            # Hover text details
            hover = (
                f"<b>API:</b> {node}<br>"
                f"<b>Category:</b> {category}<br>"
                f"<b>In-Degree:</b> {d.get('in_degree', 0)}<br>"
                f"<b>Out-Degree:</b> {d.get('out_degree', 0)}<br>"
                f"<b>Degree Centrality:</b> {d.get('centrality', 0.0)}<br>"
                f"<b>Risk Weight:</b> {d.get('risk_weight', 0.1)}"
            )
            node_hover_texts.append(hover)

        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode="markers+text",
            hoverinfo="text",
            text=node_labels,
            textposition="top center",
            textfont=dict(size=9, color="#2B2D42"),
            hovertext=node_hover_texts,
            marker=dict(
                color=node_colors,
                size=node_sizes,
                line=dict(color=node_borders, width=2)
            ),
            name="API Nodes"
        )

        fig = go.Figure(
            data=[normal_edges_trace, highlight_edges_trace, node_trace],
            layout=go.Layout(
                title=dict(text=title, font=dict(size=16, color="#1D3557")),
                showlegend=True,
                hovermode="closest",
                margin=dict(b=20, l=10, r=10, t=50),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                plot_bgcolor="#F8F9FA",
                paper_bgcolor="#FFFFFF",
                height=550
            )
        )
        return fig
