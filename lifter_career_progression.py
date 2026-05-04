"""
lifter_career_progression.py
-----------------------------
Produces an interactive line chart showing a lifter's total across meets over time.
Designed to be called from the Streamlit app with a lifter name as input,
but can also be run standalone to preview a specific lifter.

Inputs:  powerlifting_fake_data.csv
Outputs: plotly Figure object (for Streamlit) OR opens in browser (standalone)

External library: plotly  (pip install plotly)
  - plotly was chosen for its interactive hover tooltips, zoom, and pan,
    which let coaches quickly inspect individual meet performances.
  - The Figure object returned by get_career_chart() plugs directly into
    Streamlit via st.plotly_chart().

To swap in real data: replace CSV_PATH. Columns needed:
  'name', 'date', 'total', 'squat', 'bench', 'deadlift', 'meet_name',
  'weight_class', 'place'
"""

import pandas as pd
import plotly.graph_objects as go

# ── Config ────────────────────────────────────────────────────────────────────
CSV_PATH = "powerlifting_fake_data.csv"


# ── Core function (called by Streamlit app) ───────────────────────────────────
def get_career_chart(lifter_name: str, df: pd.DataFrame = None) -> go.Figure:
    """
    Build and return a plotly Figure for the given lifter's career progression.

    Parameters
    ----------
    lifter_name : str   — exact name string as it appears in the 'name' column
    df          : DataFrame (optional) — pass pre-loaded df to avoid re-reading CSV

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if df is None:
        df = pd.read_csv(CSV_PATH)

    # Filter to this lifter and sort chronologically
    lifter_df = df[df["name"] == lifter_name].copy()
    lifter_df["date"] = pd.to_datetime(lifter_df["date"])
    lifter_df = lifter_df.sort_values("date")

    if lifter_df.empty:
        raise ValueError(f"No results found for lifter: '{lifter_name}'")

    # ── Build figure ──────────────────────────────────────────────────────────
    fig = go.Figure()

    # Total line — primary story
    fig.add_trace(go.Scatter(
        x=lifter_df["date"],
        y=lifter_df["total"],
        mode="lines+markers",
        name="Total",
        line=dict(color="#E63946", width=3),
        marker=dict(size=9, symbol="circle"),
        customdata=lifter_df[["meet_name", "place", "weight_class"]].values,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Date: %{x|%b %d, %Y}<br>"
            "Total: <b>%{y} kg</b><br>"
            "Place: %{customdata[1]}<br>"
            "Weight Class: %{customdata[2]}"
            "<extra></extra>"
        )
    ))

    # Individual lift lines — secondary detail
    for lift, color in [("squat", "#457B9D"), ("bench", "#A8DADC"), ("deadlift", "#F4A261")]:
        fig.add_trace(go.Scatter(
            x=lifter_df["date"],
            y=lifter_df[lift],
            mode="lines+markers",
            name=lift.capitalize(),
            line=dict(color=color, width=1.5, dash="dot"),
            marker=dict(size=6),
            hovertemplate=f"{lift.capitalize()}: <b>%{{y}} kg</b><extra></extra>"
        ))

    # ── Layout ────────────────────────────────────────────────────────────────
    fig.update_layout(
        title=dict(
            text=f"Career Progression — {lifter_name}",
            font=dict(size=20, color="#1D3557"),
            x=0.05
        ),
        xaxis=dict(
            title="Meet Date",
            showgrid=True,
            gridcolor="#E0E0E0",
            tickformat="%b %Y"
        ),
        yaxis=dict(
            title="Weight (kg)",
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
        hovermode="x unified",
        height=480
    )

    return fig


# ── Standalone preview ────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)

    # Pick any lifter from the dataset to preview
    sample_lifter = df["name"].value_counts().idxmax()
    print(f"Previewing lifter: {sample_lifter}")
    print(f"  Meets entered : {len(df[df['name'] == sample_lifter])}")

    fig = get_career_chart(sample_lifter, df)
    fig.show()   # opens in browser
