
import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Cricket Statistics Dashboard",
    page_icon="🏏",
    layout="wide"
)

DATA_FOLDER = Path(__file__).parent

matches = pd.read_csv(DATA_FOLDER / "match_summary.csv")
innings = pd.read_csv(DATA_FOLDER / "innings_summary.csv")

st.title("🏏 Cricket Statistics Dashboard")
st.write("T20 International Cricket Data Analysis and Winner Prediction")

# Sidebar filters
st.sidebar.header("Match Filters")

match_types = sorted(matches["match_type"].dropna().unique().tolist())

selected_type = st.sidebar.selectbox(
    "Select Match Type",
    ["All"] + match_types
)

years = sorted(matches["year"].dropna().astype(str).unique().tolist())

selected_year = st.sidebar.selectbox(
    "Select Year",
    ["All"] + years
)

# Apply filters
filtered_matches = matches.copy()

if selected_type != "All":
    filtered_matches = filtered_matches[
        filtered_matches["match_type"] == selected_type
    ]

if selected_year != "All":
    filtered_matches = filtered_matches[
        filtered_matches["year"].astype(str) == selected_year
    ]

# Select innings belonging to filtered matches
filtered_match_ids = filtered_matches["match_id"].unique()

filtered_innings = innings[
    innings["match_id"].isin(filtered_match_ids)
]

# Calculate metrics
total_matches = filtered_matches["match_id"].nunique()

total_teams = pd.concat([
    filtered_matches["team1"],
    filtered_matches["team2"]
]).nunique()

total_runs = filtered_innings["total_runs"].sum()
total_wickets = filtered_innings["wickets_lost"].sum()

# Display metrics
st.subheader("Tournament Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Matches", f"{total_matches:,}")
col2.metric("Total Teams", f"{total_teams:,}")
col3.metric("Total Runs", f"{total_runs:,}")
col4.metric("Total Wickets", f"{total_wickets:,}")

# Match preview
st.subheader("Match Data Preview")
st.dataframe(
    filtered_matches.head(10),
    use_container_width=True
)

st.caption(f"Showing {total_matches:,} matches after applying filters.")


# Year-wise Match Trends
st.subheader("📈 Year-wise Match Trends")

yearly_matches = (
    filtered_matches.groupby("year")["match_id"]
    .nunique()
    .reset_index()
)

yearly_matches.columns = ["Year", "Matches"]

st.bar_chart(
    yearly_matches,
    x="Year",
    y="Matches",
    height=450
)
