"""
================================================================================
streamlit_app.py  -  SE370 Powerlifting Meet Predictor
================================================================================
Run with:  streamlit run streamlit_app.py

PAGES:
    1. Upcoming Meets         - USAPL scraped meets + GIS map + filterable table
    2. Meet Locations         - Historical meet locations GIS map
    3. Career Progression     - Lifter performance over time
    4. Weight Class Breakdown - Average lifts by weight class and division
    5. Meet Predictor         - Enter lifts, predict placement at upcoming meets

FILES NEEDED (same folder as this file):
    real_data.csv          - cleaned OpenPowerlifting data (prepare_real_data.py)
    usapl_meet_stats.csv   - scraped USAPL upcoming meets

EXTERNAL LIBRARIES (not in SE370 curriculum):
    folium / streamlit_folium - interactive maps
    geopy                     - geocoding and geodesic distance
================================================================================
"""

import re
import time
import pandas as pd
import streamlit as st
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
from geopy.geocoders import Nominatim
from geopy.distance import geodesic

from lifter_career_progression import get_career_chart
from weight_class_analysis import get_weight_class_chart

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Powerlifting Meet Predictor",
    page_icon="",
    layout="wide"
)

# ── State-level GPS fallback coordinates ──────────────────────────────────────
STATE_COORDS = {
    "AL": (32.3617, -86.2792), "AK": (64.2008, -153.4937),
    "AZ": (33.4484, -112.0740), "AR": (34.7465, -92.2896),
    "CA": (36.7783, -119.4179), "CO": (39.5501, -105.7821),
    "CT": (41.6032, -73.0877),  "DE": (38.9108, -75.5277),
    "FL": (27.9944, -81.7603),  "GA": (32.1656, -82.9001),
    "HI": (19.8968, -155.5828), "ID": (44.0682, -114.7420),
    "IL": (40.6331, -89.3985),  "IN": (40.2672, -86.1349),
    "IA": (41.8780, -93.0977),  "KS": (39.0119, -98.4842),
    "KY": (37.8393, -84.2700),  "LA": (31.2448, -92.1450),
    "ME": (45.2538, -69.4455),  "MD": (39.0458, -76.6413),
    "MA": (42.4072, -71.3824),  "MI": (44.3148, -85.6024),
    "MN": (46.7296, -94.6859),  "MS": (32.7416, -89.6787),
    "MO": (37.9643, -91.8318),  "MT": (46.8797, -110.3626),
    "NE": (41.4925, -99.9018),  "NV": (38.8026, -116.4194),
    "NH": (43.1939, -71.5724),  "NJ": (40.0583, -74.4057),
    "NM": (34.5199, -105.8701), "NY": (42.1657, -74.9481),
    "NC": (35.7596, -79.0193),  "ND": (47.5515, -101.0020),
    "OH": (40.4173, -82.9071),  "OK": (35.5653, -96.9289),
    "OR": (44.5720, -122.0709), "PA": (41.2033, -77.1945),
    "RI": (41.6809, -71.5118),  "SC": (33.8569, -80.9450),
    "SD": (43.9695, -99.9018),  "TN": (35.5175, -86.5804),
    "TX": (31.9686, -99.9018),  "UT": (39.3210, -111.0937),
    "VT": (44.5588, -72.5778),  "VA": (37.4316, -78.6569),
    "WA": (47.7511, -120.7401), "WV": (38.5976, -80.4549),
    "WI": (43.7844, -88.7879),  "WY": (43.0760, -107.2903),
    "DC": (38.9072, -77.0369),
}


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_hist():
    df = pd.read_csv("real_data.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data
def load_usapl():
    df = pd.read_csv("usapl_meet_stats.csv")
    df = df.rename(columns={
        "Name of meet":                      "meet_name",
        "State":                             "state",
        "City":                              "city",
        "Date of meet":                      "date_raw",
        "Weight classes(KG)":                "weight_classes",
        "Wining totals by weight class(KG)": "winning_totals",
        "Top 5 totals":                      "top5_totals",
        "Number of participants":            "participants",
    })
    df["date_start"] = pd.to_datetime(
        df["date_raw"].str.split(" - ").str[0].str.strip(),
        errors="coerce"
    )
    df = df.sort_values("date_start").reset_index(drop=True)

    geo = Nominatim(user_agent="se370_powerlifting")
    lats, lons = [], []
    for _, row in df.iterrows():
        fb = STATE_COORDS.get(str(row["state"]).strip().upper(), (39.5, -98.35))
        try:
            loc = geo.geocode(f"{row['city']}, {row['state']}, USA", timeout=8)
            if loc:
                lats.append(loc.latitude)
                lons.append(loc.longitude)
            else:
                lats.append(fb[0])
                lons.append(fb[1])
            time.sleep(1)
        except Exception:
            lats.append(fb[0])
            lons.append(fb[1])
    df["latitude"]  = lats
    df["longitude"] = lons
    return df


hist  = load_hist()
usapl = load_usapl()


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .sb-title {
        font-size: 22px;
        font-weight: 800;
        color: #C0392B;
        letter-spacing: 1px;
    }
    .sb-subtitle {
        font-size: 12px;
        color: #888888;
        margin-bottom: 16px;
    }
    .sb-section {
        font-size: 11px;
        font-weight: 700;
        color: #AAAAAA;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-top: 14px;
        margin-bottom: 6px;
    }
    div[role="radiogroup"] label {
        padding: 8px 12px !important;
        border-radius: 6px !important;
        margin-bottom: 4px !important;
        font-size: 14px !important;
        display: block !important;
        cursor: pointer !important;
    }
    div[role="radiogroup"] label:hover {
        background-color: rgba(192, 57, 43, 0.1) !important;
    }
</style>
""", unsafe_allow_html=True)

st.sidebar.markdown('<div class="sb-title">POWERLIFT</div>', unsafe_allow_html=True)
st.sidebar.markdown('<div class="sb-subtitle">Meet Predictor & Analytics</div>', unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.markdown('<div class="sb-section">Navigate</div>', unsafe_allow_html=True)

PAGES = {
    "Upcoming Meets":      "Browse upcoming USAPL meets with dates and map",
    "Meet Locations":      "Interactive map of all historical meet locations",
    "Career Progression":  "Track a lifter's performance over time",
    "Weight Class":        "Average lifts by weight class and division",
    "Meet Predictor":      "Enter your lifts and predict your placement",
}

page = st.sidebar.radio("", list(PAGES.keys()), label_visibility="collapsed")
st.sidebar.markdown("---")
st.sidebar.caption(PAGES[page])
st.sidebar.markdown("---")
st.sidebar.markdown('<div class="sb-section">Data</div>', unsafe_allow_html=True)
st.sidebar.caption(f"**{len(hist):,}** historical results")
st.sidebar.caption(f"**{hist['meet_id'].nunique():,}** meets in database")
st.sidebar.caption(f"**{len(usapl)}** upcoming USAPL meets")


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_user_coords(city, state):
    try:
        loc = Nominatim(user_agent="se370_powerlifting").geocode(
            f"{city}, {state}, USA", timeout=8
        )
        if loc:
            return (loc.latitude, loc.longitude)
    except Exception:
        pass
    return STATE_COORDS.get(state.strip().upper())


def dist_miles(a, b):
    return round(geodesic(a, b).miles, 1)


def predict_placement(user_total, competitor_totals):
    if len(competitor_totals) < 2:
        return None
    s         = sorted(competitor_totals, reverse=True)
    n         = len(s)
    place     = sum(1 for t in s if t > user_total) + 1
    percentile = round((1 - (place - 1) / n) * 100, 1)
    to_win    = round(s[0] + 0.5, 1)
    to_podium = round(s[min(2, n - 1)] + 0.5, 1)
    return {
        "place":      place,
        "n":          n,
        "percentile": percentile,
        "to_win":     to_win,
        "to_podium":  to_podium,
        "gap_win":    round(to_win - user_total, 1),
        "gap_podium": round(to_podium - user_total, 1),
    }


def parse_totals(top5_str):
    s    = str(top5_str)
    nums = []
    brackets = re.findall(r"\[([^\]]+)\]", s)
    if brackets:
        for bracket in brackets:
            for x in bracket.split(","):
                try:
                    v = float(x.strip())
                    if v > 200:
                        nums.append(v)
                except ValueError:
                    pass
        return nums
    for x in re.findall(r":\s*(\d+(?:\.\d+)?)", s):
        try:
            v = float(x)
            if v > 200:
                nums.append(v)
        except ValueError:
            pass
    return nums


def light_map(center=(39.5, -98.35), zoom=4):
    return folium.Map(location=center, zoom_start=zoom, tiles="CartoDB positron")


# ==============================================================================
# PAGE 1 - UPCOMING MEETS
# ==============================================================================
if page == "Upcoming Meets":
    st.title("Upcoming USAPL Powerlifting Meets")
    st.markdown(
        f"**{len(usapl)} upcoming meets** scraped from usapowerlifting.com — "
        "filter by state or date range using the sidebar."
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown('<div class="sb-section">Filters</div>', unsafe_allow_html=True)
    states    = ["All States"] + sorted(usapl["state"].dropna().unique().tolist())
    sel_state = st.sidebar.selectbox("State", states)
    min_date  = usapl["date_start"].min().date()
    max_date  = usapl["date_start"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range", value=(min_date, max_date),
        min_value=min_date, max_value=max_date
    )

    filt = usapl.copy()
    if sel_state != "All States":
        filt = filt[filt["state"] == sel_state]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        filt = filt[
            (filt["date_start"] >= pd.Timestamp(date_range[0])) &
            (filt["date_start"] <= pd.Timestamp(date_range[1]))
        ]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meets Found", len(filt))
    c2.metric("States", filt["state"].nunique())
    avg_p = filt["participants"].mean()
    c3.metric("Avg Participants", f"{avg_p:.0f}" if pd.notna(avg_p) else "N/A")
    if not filt.empty and filt["date_start"].notna().any():
        nxt = filt.dropna(subset=["date_start"]).iloc[0]
        c4.metric("Next Meet", f"{nxt['city']}, {nxt['state']}")

    st.markdown("---")
    st.subheader("Meet Locations")
    map_data = filt.dropna(subset=["latitude", "longitude"])
    m = light_map()
    cluster = MarkerCluster().add_to(m)

    for _, row in map_data.iterrows():
        ds = (row["date_start"].strftime("%b %d, %Y")
              if pd.notna(row["date_start"]) else row["date_raw"])
        ps = (f"{int(row['participants'])} lifters"
              if pd.notna(row["participants"]) else "TBD")
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(
                f"<div style='font-family:Arial;width:225px;'>"
                f"<b>{row['meet_name']}</b><br>"
                f"<hr style='margin:4px 0;'>"
                f"{row['city']}, {row['state']}<br>"
                f"{ds}<br>{ps}</div>",
                max_width=240
            ),
            tooltip=f"{row['meet_name']} -- {ds}",
            icon=folium.Icon(color="blue", icon="calendar", prefix="fa")
        ).add_to(cluster)

    st_folium(m, width=1100, height=500)

    st.subheader("Full Meet Schedule")
    display = filt[["meet_name", "state", "city", "date_raw", "participants"]].copy()
    display.columns = ["Meet Name", "State", "City", "Date", "Participants"]
    display = display.sort_values("Date").reset_index(drop=True)
    display.index += 1
    st.dataframe(display, use_container_width=True)


# ==============================================================================
# PAGE 2 - HISTORICAL MEET LOCATIONS
# ==============================================================================
elif page == "Meet Locations":
    st.title("Historical Powerlifting Meet Locations")
    st.markdown("All meets in the OpenPowerlifting database. Click any marker for details.")

    meets = (
        hist.groupby(["meet_id", "meet_name", "city", "state", "latitude", "longitude"])
        .agg(num_lifters=("lifter_id", "nunique"), date=("date", "min"))
        .reset_index()
    )

    m = light_map()
    cluster = MarkerCluster().add_to(m)

    for _, row in meets.iterrows():
        folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(
                f"<div style='font-family:Arial;width:200px;'>"
                f"<b>{row['meet_name']}</b><br>"
                f"<hr style='margin:4px 0;'>"
                f"{row['city']}, {row['state']}<br>"
                f"{row['date'].strftime('%b %d, %Y')}<br>"
                f"{row['num_lifters']} lifters</div>",
                max_width=220
            ),
            tooltip=f"{row['meet_name']} -- {row['city']}, {row['state']}",
            icon=folium.Icon(color="red", icon="star", prefix="fa")
        ).add_to(cluster)

    st_folium(m, width=1100, height=580)


# ==============================================================================
# PAGE 3 - CAREER PROGRESSION
# ==============================================================================
elif page == "Career Progression":
    st.title("Lifter Career Progression")

    multi = hist.groupby("name").filter(lambda x: len(x) > 1)
    names = sorted(multi["name"].unique())

    # Search bar — type a name to jump straight to it in the dropdown
    # The full list stays intact — search just moves the match to the top
    st.sidebar.markdown('<div class="sb-section">Search</div>', unsafe_allow_html=True)
    search = st.sidebar.text_input("Search lifter name", "")

    if search.strip():
        # Split into matches (top) and non-matches (rest of full list)
        matches     = [n for n in names if search.strip().lower() in n.lower()]
        non_matches = [n for n in names if search.strip().lower() not in n.lower()]
        ordered_names = matches + non_matches
        if matches:
            st.sidebar.caption(f"{len(matches)} match(es) — shown at top of list")
        else:
            st.sidebar.caption("No matches found — showing full list")
            ordered_names = names
    else:
        ordered_names = names

    sel = st.sidebar.selectbox("Select Lifter", ordered_names)

    ld = hist[hist["name"] == sel].sort_values("date")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Meets Entered", len(ld))
    c2.metric("Best Total",    f"{ld['total'].max()} kg")
    c3.metric("Best Dots",     f"{ld['dots'].max()}")
    c4.metric("Weight Class",  ld["weight_class"].iloc[-1])

    st.plotly_chart(get_career_chart(sel, hist), use_container_width=True)

    with st.expander("Raw Meet History"):
        st.dataframe(
            ld[["date", "meet_name", "squat", "bench", "deadlift", "total", "place"]]
            .rename(columns=str.title)
            .reset_index(drop=True)
        )


# ==============================================================================
# PAGE 4 - WEIGHT CLASS BREAKDOWN
# ==============================================================================
elif page == "Weight Class":
    st.title("Average Lifts by Weight Class")

    equipment = st.sidebar.selectbox("Equipment", hist["equipment"].unique())
    sex = st.sidebar.radio(
        "Sex", ["M", "F"],
        format_func=lambda x: "Men" if x == "M" else "Women"
    )

    st.plotly_chart(
        get_weight_class_chart(hist, equipment_filter=equipment, sex_filter=sex),
        use_container_width=True
    )

    st.subheader("Summary Table")
    st.dataframe(
        hist[(hist["equipment"] == equipment) & (hist["sex"] == sex)]
        .groupby("weight_class")[["squat", "bench", "deadlift", "total"]]
        .agg(["mean", "max"])
        .round(1)
    )


# ==============================================================================
# PAGE 5 - MEET PREDICTOR
# ==============================================================================
elif page == "Meet Predictor":
    st.title("Meet Predictor")
    st.markdown(
        "Enter your best lifts and location to get predicted placements "
        "at upcoming meets near you."
    )

    # ── Lbs to Kg Calculator ──────────────────────────────────────────────────
    with st.expander("Lbs to Kg Converter"):
        st.markdown("Convert your lifts from pounds to kilograms before entering them below.")
        ca1, ca2, ca3 = st.columns(3)
        squat_lbs    = ca1.number_input("Squat (lbs)",    0.0, 1200.0, 0.0, 5.0, key="sq_lbs")
        bench_lbs    = ca2.number_input("Bench (lbs)",    0.0, 900.0,  0.0, 5.0, key="bn_lbs")
        deadlift_lbs = ca3.number_input("Deadlift (lbs)", 0.0, 1200.0, 0.0, 5.0, key="dl_lbs")
        cb1, cb2, cb3 = st.columns(3)
        cb1.metric("Squat (kg)",    f"{round(squat_lbs * 0.453592, 2)}")
        cb2.metric("Bench (kg)",    f"{round(bench_lbs * 0.453592, 2)}")
        cb3.metric("Deadlift (kg)", f"{round(deadlift_lbs * 0.453592, 2)}")
        total_lbs = squat_lbs + bench_lbs + deadlift_lbs
        total_kg  = round(total_lbs * 0.453592, 2)
        st.info(f"Total: **{total_lbs} lbs** = **{total_kg} kg**")

    st.markdown("---")

    # ── Input form ────────────────────────────────────────────────────────────
    st.subheader("Your Lifts (kg)")
    col1, col2, col3 = st.columns(3)
    squat    = col1.number_input("Best Squat (kg)",    0.0, 500.0, 150.0, 2.5)
    bench    = col2.number_input("Best Bench (kg)",    0.0, 400.0, 100.0, 2.5)
    deadlift = col3.number_input("Best Deadlift (kg)", 0.0, 500.0, 180.0, 2.5)
    user_total = round(squat + bench + deadlift, 1)
    st.markdown(f"### Your Total: **{user_total} kg**")

    st.subheader("Your Location")
    col4, col5, col6 = st.columns(3)
    user_city  = col4.text_input("City", "West Point")
    user_state = col5.text_input("State (2-letter abbreviation)", "NY")
    max_dist   = col6.slider("Max distance (miles)", 50, 1000, 300, 50)

    if st.button("Predict My Placement", type="primary"):
        st.session_state.update({
            "ran":      True,
            "total":    user_total,
            "city":     user_city,
            "state":    user_state,
            "max_dist": max_dist,
            "squat":    squat,
            "bench":    bench,
            "deadlift": deadlift,
        })

    if not st.session_state.get("ran"):
        st.stop()

    T  = st.session_state["total"]
    UC = st.session_state["city"]
    US = st.session_state["state"]
    MD = st.session_state["max_dist"]
    SQ = st.session_state["squat"]
    BN = st.session_state["bench"]
    DL = st.session_state["deadlift"]

    user_coords = get_user_coords(UC, US)
    if not user_coords:
        st.warning(f"Could not find '{UC}, {US}'. Check your state abbreviation.")
        user_coords = (39.5, -98.35)

    # ── Section 1: Overall historical prediction ──────────────────────────────
    st.markdown("---")
    st.subheader("Overall Historical Prediction")
    st.caption("How your total ranks against all competitors in the historical database.")

    pred_all = predict_placement(T, hist["total"].tolist())
    if pred_all:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Place", f"{pred_all['place']} / {pred_all['n']}")
        m2.metric("Percentile",      f"Top {100 - pred_all['percentile']}%")
        m3.metric("Need to Podium",  f"{pred_all['to_podium']} kg",
                  delta=f"{pred_all['gap_podium']:+.1f} kg", delta_color="inverse")
        m4.metric("Need to Win",     f"{pred_all['to_win']} kg",
                  delta=f"{pred_all['gap_win']:+.1f} kg", delta_color="inverse")

        p, n = pred_all["place"], pred_all["n"]
        if p == 1:
            st.success(f"Your total of **{T} kg** would WIN against all historical competitors.")
        elif p <= 3:
            st.success(f"You would historically podium ({p} of {n}).")
        elif p <= n * 0.5:
            st.info(f"Top half of all historical competitors ({p} of {n}).")
        else:
            st.warning(f"Place {p} of {n} historically. "
                       f"Need **{pred_all['gap_podium']} more kg** to podium.")

    # ── Section 2: Upcoming meet predictions ─────────────────────────────────
    st.markdown("---")
    st.subheader("Predicted Placement at Upcoming Meets Near You")
    st.markdown(
        f"Upcoming meets within **{MD} miles** of {UC}, {US} "
        "ranked by best competitive fit."
    )

    with st.spinner("Scoring upcoming meets..."):
        scored = []
        for _, row in usapl.dropna(subset=["latitude", "longitude"]).iterrows():
            d = dist_miles(user_coords, (row["latitude"], row["longitude"]))
            if d > MD:
                continue

            ds = (row["date_start"].strftime("%b %d, %Y")
                  if pd.notna(row["date_start"]) else str(row["date_raw"]))

            participants = (
                int(row["participants"])
                if pd.notna(row.get("participants")) and
                str(row.get("participants")) not in ("N/A", "nan")
                else None
            )

            totals = parse_totals(row.get("top5_totals", ""))

            if len(totals) < 2:
                scored.append({
                    "meet_name":    row["meet_name"],
                    "city":         row["city"],
                    "state":        row["state"],
                    "date":         ds,
                    "date_sort":    row["date_start"],
                    "dist":         d,
                    "participants": participants,
                    "has_pred":     False,
                    "score":        0.4 * (1 - d / MD),
                    "lat":          row["latitude"],
                    "lon":          row["longitude"],
                })
                continue

            pred = predict_placement(T, totals)
            if not pred:
                continue

            if participants and participants > pred["n"]:
                scale      = participants / pred["n"]
                place      = max(1, round(pred["place"] * scale))
                field_size = participants
            else:
                place      = pred["place"]
                field_size = pred["n"]

            pct_rank   = place / field_size
            comp_score = 1 - abs(pct_rank - 0.3)
            dist_score = 1 - (d / MD)
            score      = round(0.6 * comp_score + 0.4 * dist_score, 4)

            scored.append({
                "meet_name":    row["meet_name"],
                "city":         row["city"],
                "state":        row["state"],
                "date":         ds,
                "date_sort":    row["date_start"],
                "dist":         d,
                "participants": participants or field_size,
                "has_pred":     True,
                "place":        place,
                "field_size":   field_size,
                "to_podium":    pred["to_podium"],
                "to_win":       pred["to_win"],
                "gap_podium":   pred["gap_podium"],
                "gap_win":      pred["gap_win"],
                "score":        score,
                "lat":          row["latitude"],
                "lon":          row["longitude"],
            })

    if not scored:
        st.info(f"No upcoming meets found within {MD} miles. Try increasing the max distance.")
        st.stop()

    scored_df = (
        pd.DataFrame(scored)
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    st.markdown(f"Found **{len(scored_df)} upcoming meets** near you.")

    # Per-meet prediction cards
    for rank, m in enumerate(scored_df.head(5).to_dict("records"), start=1):
        with st.container():
            if m["has_pred"]:
                p, n = m["place"], m["field_size"]
                if p == 1:
                    fn = st.success
                    msg = "You would likely WIN this meet."
                elif p <= 3:
                    fn = st.success
                    msg = f"You would likely podium ({p} of {n})."
                elif p <= n * 0.5:
                    fn = st.info
                    msg = f"Top half of the field -- {p} of {n}."
                else:
                    fn = st.warning
                    msg = f"Predicted {p} of {n} -- a tough challenge."

                st.markdown(f"### #{rank} -- {m['meet_name']}")

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Date",         m["date"])
                c2.metric("Location",     f"{m['city']}, {m['state']}")
                c3.metric("Distance",     f"{m['dist']} mi away")
                c4.metric("Registered",   f"{m['participants']} lifters")

                p1, p2, p3, p4 = st.columns(4)
                p1.metric("Predicted Place", f"{p} of {n}",
                          help="Based on top 5 totals from this meet's historical data")
                p2.metric("Your Total",       f"{T} kg")
                p3.metric("Need to Podium",   f"{m['to_podium']} kg",
                          delta=f"{m['gap_podium']:+.1f} kg", delta_color="inverse")
                p4.metric("Need to Win",      f"{m['to_win']} kg",
                          delta=f"{m['gap_win']:+.1f} kg", delta_color="inverse")
                fn(msg)

            else:
                st.markdown(f"### #{rank} -- {m['meet_name']}")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Date",       m["date"])
                c2.metric("Location",   f"{m['city']}, {m['state']}")
                c3.metric("Distance",   f"{m['dist']} mi away")
                c4.metric("Registered", f"{m['participants'] or 'TBD'} lifters")
                st.warning(
                    "No historical top 5 data available for this meet. "
                    "A placement prediction cannot be made."
                )

            st.markdown("---")

    # Full ranked table
    with st.expander(f"See all {len(scored_df)} upcoming meets near you"):
        rows = []
        for m in scored_df.to_dict("records"):
            rows.append({
                "Meet":                m["meet_name"],
                "City":                m["city"],
                "State":               m["state"],
                "Date":                m["date"],
                "Distance (mi)":       m["dist"],
                "Registered":          m.get("participants", "N/A"),
                "Pred. Place":         f"{m['place']} of {m['field_size']}" if m["has_pred"] else "N/A",
                "Need to Podium (kg)": m["to_podium"] if m["has_pred"] else "N/A",
                "Need to Win (kg)":    m["to_win"]    if m["has_pred"] else "N/A",
            })
        disp = pd.DataFrame(rows)
        disp.index = range(1, len(disp) + 1)
        st.dataframe(disp, use_container_width=True)

    # GIS map
    st.subheader("Upcoming Meets Near You")
    rec_map = light_map(center=[user_coords[0], user_coords[1]], zoom=5)
    folium.Marker(
        location=user_coords,
        tooltip="Your Location",
        icon=folium.Icon(color="blue", icon="home", prefix="fa")
    ).add_to(rec_map)

    for rank, m in enumerate(scored_df.to_dict("records"), start=1):
        pred_txt = (
            f"Pred. place: {m['place']} of {m['field_size']}<br>"
            f"Need to podium: {m['to_podium']} kg<br>"
            f"Need to win: {m['to_win']} kg"
            if m["has_pred"] else "No prediction data available"
        )
        folium.Marker(
            location=[m["lat"], m["lon"]],
            popup=folium.Popup(
                f"<div style='font-family:Arial;width:230px;'>"
                f"<b>#{rank} {m['meet_name']}</b><br>"
                f"<hr style='margin:4px 0;'>"
                f"{m['city']}, {m['state']}<br>"
                f"{m['date']}<br>"
                f"{m['dist']} miles away<br>"
                f"{pred_txt}</div>",
                max_width=245
            ),
            tooltip=f"#{rank} {m['meet_name']} ({m['dist']} mi)",
            icon=folium.Icon(color="green", icon="calendar", prefix="fa")
        ).add_to(rec_map)

    st_folium(rec_map, width=1100, height=450)

    # ── Section 3: Competitor breakdown ──────────────────────────────────────
    st.markdown("---")
    st.subheader("Competitor Breakdown -- Historical Meet")
    st.markdown(
        "Select any past meet to see exactly where your total ranks "
        "against everyone who competed."
    )

    sel_meet = st.selectbox("Select a Historical Meet",
                            sorted(hist["meet_name"].unique()))

    meet_df = hist[hist["meet_name"] == sel_meet][
        ["name", "total", "squat", "bench", "deadlift", "weight_class", "equipment"]
    ].copy()

    user_row = pd.DataFrame([{
        "name":         "YOU",
        "total":        T,
        "squat":        SQ,
        "bench":        BN,
        "deadlift":     DL,
        "weight_class": "--",
        "equipment":    "--",
    }])

    combined = (
        pd.concat([meet_df, user_row], ignore_index=True)
        .sort_values("total", ascending=False)
        .reset_index(drop=True)
    )
    combined.insert(0, "Place", range(1, len(combined) + 1))
    combined["is_user"] = combined["name"] == "YOU"

    if len(combined) <= 1:
        st.info(f"No historical competitors found for **{sel_meet}**.")
    else:
        disp = combined.drop(columns=["is_user"])
        styled = disp.style.apply(
            lambda row: [
                "background-color: #fff3cd; font-weight: bold"
                if combined.loc[row.name, "is_user"] else ""
                for _ in row
            ], axis=1
        )
        st.dataframe(styled, use_container_width=True)

        user_place = combined[combined["is_user"]].iloc[0]["Place"]
        st.info(
            f"At **{sel_meet}**, your total of **{T} kg** would place "
            f"**{user_place} out of {len(combined) - 1}** competitors "
            "across all divisions."
        )
