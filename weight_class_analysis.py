"""
weight_class_analysis.py
-------------------------
Produces an interactive bar chart comparing average squat, bench, and deadlift
totals broken down by weight class. Helps lifters see where they stand relative
to competitors in the same or adjacent weight classes.

Inputs:  powerlifting_fake_data.csv
Outputs: plotly Figure object (for Streamlit) OR opens in browser (standalone)

External library: plotly  (pip install plotly)
  - Same rationale as lifter_career_progression.py — interactive tooltips and
    the grouped bar chart type are well-suited to comparing multiple lifts
    across many weight classes simultaneously.

To swap in real data: replace CSV_PATH. Columns needed:
  'weight_class', 'squat', 'bench', 'deadlift', 'total', 'equipment', 'sex'
"""

import pandas as pd
import plotly.graph_objects as go

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH = "powerlifting_fake_data.csv"

# Ordered weight classes so x-axis displays lightest → heaviest
WEIGHT_CLASS_ORDER = ["59kg", "66kg", "74kg", "83kg", "93kg", "105kg", "120kg", "120+kg"]


# ── Core function (called by Streamlit app) ───────────────────────────────────
def get_weight_class_chart(
    df: pd.DataFrame = None,
    equipment_filter: str = "Raw",
    sex_filter: str = "M"
) -> go.Figure:
    """
    Build and return a grouped bar chart of avg lift by weight class.

    Parameters
    ----------
    df               : DataFrame (optional) — pass pre-loaded df to avoid re-reading CSV
    equipment_filter : str — 'Raw', 'Single-ply', or 'Multi-ply'
    sex_filter       : str — 'M' or 'F'

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if df is None:
        df = pd.read_csv(CSV_PATH)

    # Apply filters — lets users narrow to their specific division
    filtered = df[
        (df["equipment"] == equipment_filter) &
        (df["sex"] == sex_filter)
    ].copy()

    if filtered.empty:
        raise ValueError(f"No data found for equipment='{equipment_filter}', sex='{sex_filter}'")

    # Aggregate: average of each lift per weight class
    agg = (
        filtered.groupby("weight_class")[["squat", "bench", "deadlift", "total"]]
        .mean()
        .round(1)
        .reset_index()
    )

    # Enforce correct weight class ordering on x-axis
    agg["weight_class"] = pd.Categorical(agg["weight_class"], categories=WEIGHT_CLASS_ORDER, ordered=True)
    agg = agg.sort_values("weight_class")

    # Count number of results per class for tooltip context
    counts = filtered.groupby("weight_class").size().reset_index(name="count")
    agg = agg.merge(counts, on="weight_class")

    # ── Build grouped bar chart ───────────────────────────────────────────────
    fig = go.Figure()

    lift_colors = {
        "squat":    "#457B9D",
        "bench":    "#A8DADC",
        "deadlift": "#F4A261"
    }

    for lift, color in lift_colors.items():
        fig.add_trace(go.Bar(
            name=lift.capitalize(),
            x=agg["weight_class"],
            y=agg[lift],
            marker_color=color,
            text=agg[lift],
            textposition="outside",
            texttemplate="%{text} kg",
            customdata=agg[["total", "count"]].values,
            hovertemplate=(
                f"<b>{lift.capitalize()}</b><br>"
                "Weight Class: %{x}<br>"
                f"Avg {lift.capitalize()}: <b>%{{y}} kg</b><br>"
                "Avg Total: %{customdata[0]} kg<br>"
                "Sample size: %{customdata[1]} entries"
                "<extra></extra>"
            )
        ))

    # ── Layout ────────────────────────────────────────────────────────────────
    sex_label = "Men" if sex_filter == "M" else "Women"
    fig.update_layout(
        title=dict(
            text=f"Average Lifts by Weight Class — {sex_label} / {equipment_filter}",
            font=dict(size=20, color="#1D3557"),
            x=0.05
        ),
        barmode="group",
        xaxis=dict(
            title="Weight Class",
            categoryorder="array",
            categoryarray=WEIGHT_CLASS_ORDER
        ),
        yaxis=dict(
            title="Average Weight (kg)",
            showgrid=True,
            gridcolor="#E0E0E0"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        height=500,
        uniformtext_minsize=8,
        uniformtext_mode="hide"
    )

    return fig


# ── Standalone preview ────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)
    print(f"Rows loaded     : {len(df)}")
    print(f"Weight classes  : {sorted(df['weight_class'].unique())}")
    print(f"Equipment types : {df['equipment'].unique()}")

    fig = get_weight_class_chart(df, equipment_filter="Raw", sex_filter="M")
    fig.show()   # opens in browser
