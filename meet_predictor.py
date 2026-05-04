"""
meet_predictor.py
-----------------
Core prediction logic for the SE370 Powerlifting Meet Predictor.

Given a lifter's squat, bench, deadlift, weight class, equipment type,
and location, this module:

  1. Calculates their total
  2. Looks up historical results from the same weight class + equipment
  3. Predicts placement at a selected upcoming meet
  4. Calculates what total is needed to podium (top 3) or win
  5. Recommends upcoming meets based on competitiveness + distance
  6. Returns a table of expected competitors

External library: geopy (pip install geopy)
  - Used to calculate the distance between the lifter's city and each
    upcoming meet location using geodesic distance (great-circle distance).
  - Chosen because it handles coordinate math cleanly without manual
    Haversine formula implementation.

Inputs:
  - df         : full historical results DataFrame (from lifting.db)
  - user input : squat, bench, deadlift, weight_class, equipment, city, state

Outputs:
  - Predicted place at a selected meet
  - Total needed to podium / win
  - Recommended meets ranked by competitiveness + distance
  - Competitor table
"""

import pandas as pd
import numpy as np
from geopy.distance import geodesic
from geopy.geocoders import Nominatim


# ── Geocoding helper ──────────────────────────────────────────────────────────

def get_coordinates(city: str, state: str) -> tuple:
    """
    Convert a city + state string to (latitude, longitude) using geopy.
    Returns None if the location cannot be resolved.
    """
    geolocator = Nominatim(user_agent="se370_powerlifting")
    try:
        location = geolocator.geocode(f"{city}, {state}, USA", timeout=10)
        if location:
            return (location.latitude, location.longitude)
    except Exception:
        pass
    return None


def get_distance_miles(coord1: tuple, coord2: tuple) -> float:
    """
    Returns the geodesic distance in miles between two (lat, lon) tuples.
    """
    return round(geodesic(coord1, coord2).miles, 1)


# ── Historical analysis helpers ───────────────────────────────────────────────

def get_comparable_results(df: pd.DataFrame, weight_class: str, equipment: str) -> pd.DataFrame:
    """
    Filter historical results to same weight class and equipment type.
    Returns one row per meet, with the average and percentile totals.
    """
    filtered = df[
        (df["weight_class"] == weight_class) &
        (df["equipment"] == equipment)
    ].copy()
    return filtered


def predict_placement(user_total: float, meet_totals: list) -> dict:
    """
    Given the user's total and a list of competitor totals at a meet,
    predict where the user would place.

    Parameters
    ----------
    user_total  : float — user's squat + bench + deadlift
    meet_totals : list  — historical totals from competitors at comparable meets

    Returns dict with:
      - predicted_place : int
      - total_competitors : int
      - percentile : float
      - total_to_win : float
      - total_to_podium : float
    """
    if not meet_totals:
        return None

    # Simulate a field of competitors using historical distribution
    # Sort descending (highest total = 1st place)
    sorted_totals = sorted(meet_totals, reverse=True)
    total_competitors = len(sorted_totals)

    # Count how many competitors the user would beat
    place = sum(1 for t in sorted_totals if t > user_total) + 1
    percentile = round((1 - (place - 1) / total_competitors) * 100, 1)

    # What total is needed to win (beat everyone)
    total_to_win = round(max(sorted_totals) + 0.5, 1)

    # What total is needed to podium (top 3)
    if len(sorted_totals) >= 3:
        total_to_podium = round(sorted_totals[2] + 0.5, 1)
    else:
        total_to_podium = total_to_win

    return {
        "predicted_place":   place,
        "total_competitors": total_competitors,
        "percentile":        percentile,
        "total_to_win":      total_to_win,
        "total_to_podium":   total_to_podium,
        "gap_to_win":        round(total_to_win - user_total, 1),
        "gap_to_podium":     round(total_to_podium - user_total, 1),
    }


# ── Meet recommendation engine ────────────────────────────────────────────────

def recommend_meets(
    df: pd.DataFrame,
    user_total: float,
    weight_class: str,
    equipment: str,
    user_coords: tuple,
    max_distance_miles: float = 500,
    top_n: int = 5
) -> pd.DataFrame:
    """
    Recommends upcoming meets ranked by a competitiveness + distance score.

    Scoring logic:
      - Competitiveness score : how well the user would place (higher % = better fit)
      - Distance score        : closer meets score higher
      - Combined score        : weighted average (60% competitiveness, 40% distance)

    Parameters
    ----------
    df                  : historical results DataFrame
    user_total          : float — user's total (squat + bench + deadlift)
    weight_class        : str
    equipment           : str
    user_coords         : (lat, lon) tuple for the user's location
    max_distance_miles  : float — filter out meets beyond this distance
    top_n               : int — number of meets to return

    Returns DataFrame with columns:
      meet_name, city, state, distance_miles, predicted_place,
      total_competitors, total_to_win, total_to_podium, score
    """
    comparable = get_comparable_results(df, weight_class, equipment)

    if comparable.empty:
        return pd.DataFrame()

    # Get unique meet locations from historical data
    meet_locations = (
        comparable.groupby(["meet_name", "city", "state", "latitude", "longitude"])
        .agg(
            avg_total=("total", "mean"),
            num_competitors=("lifter_id", "nunique"),
            totals=("total", list)
        )
        .reset_index()
    )

    results = []
    for _, meet in meet_locations.iterrows():
        meet_coords = (meet["latitude"], meet["longitude"])

        # Calculate distance from user
        if user_coords:
            dist = get_distance_miles(user_coords, meet_coords)
        else:
            dist = 0

        # Skip meets too far away
        if dist > max_distance_miles:
            continue

        # Predict placement at this meet
        pred = predict_placement(user_total, meet["totals"])
        if not pred:
            continue

        # ── Scoring ──────────────────────────────────────────────────────────
        # Competitiveness score: reward meets where user places well but
        # isn't completely dominating (sweet spot = top 25-50%)
        place_pct = pred["predicted_place"] / pred["total_competitors"]
        # Score peaks when user places around top 30% (not too easy, not too hard)
        comp_score = 1 - abs(place_pct - 0.3)

        # Distance score: normalize so 0 miles = 1.0, max_distance = 0.0
        dist_score = 1 - (dist / max_distance_miles) if max_distance_miles > 0 else 1.0

        # Combined weighted score
        combined_score = round(0.6 * comp_score + 0.4 * dist_score, 4)

        results.append({
            "meet_name":         meet["meet_name"],
            "city":              meet["city"],
            "state":             meet["state"],
            "latitude":          meet["latitude"],
            "longitude":         meet["longitude"],
            "distance_miles":    dist,
            "predicted_place":   pred["predicted_place"],
            "total_competitors": pred["total_competitors"],
            "total_to_win":      pred["total_to_win"],
            "total_to_podium":   pred["total_to_podium"],
            "gap_to_win":        pred["gap_to_win"],
            "gap_to_podium":     pred["gap_to_podium"],
            "score":             combined_score,
        })

    if not results:
        return pd.DataFrame()

    rec_df = pd.DataFrame(results)
    rec_df = rec_df.sort_values("score", ascending=False).head(top_n).reset_index(drop=True)
    rec_df.index += 1   # Rank starts at 1
    return rec_df


# ── Competitor table ──────────────────────────────────────────────────────────

def get_competitor_table(
    df: pd.DataFrame,
    meet_name: str,
    weight_class: str,
    equipment: str,
    user_total: float,
    user_name: str = "YOU"
) -> pd.DataFrame:
    """
    Returns a table of historical competitors at the selected meet,
    with the user's row inserted at the correct position.

    Parameters
    ----------
    df           : historical results DataFrame
    meet_name    : str — selected meet name
    weight_class : str
    equipment    : str
    user_total   : float
    user_name    : str — label for the user's row (default: "YOU")

    Returns DataFrame sorted by total descending with a Place column.
    """
    # Pull historical competitors at this specific meet
    meet_df = df[
        (df["meet_name"] == meet_name) &
        (df["weight_class"] == weight_class) &
        (df["equipment"] == equipment)
    ][["name", "total", "squat", "bench", "deadlift", "dots"]].copy()

    # Add user row
    user_row = pd.DataFrame([{
        "name":     user_name,
        "total":    user_total,
        "squat":    None,
        "bench":    None,
        "deadlift": None,
        "dots":     None,
    }])

    combined = pd.concat([meet_df, user_row], ignore_index=True)
    combined = combined.sort_values("total", ascending=False).reset_index(drop=True)
    combined.insert(0, "Place", range(1, len(combined) + 1))

    # Highlight user row with a flag
    combined["is_user"] = combined["name"] == user_name

    return combined
