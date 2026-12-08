import pickle
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(_file_).parent


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame | None:
    path = BASE_DIR / filename
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_all_datasets() -> dict:
    matches = load_csv("match_summary.csv")
    innings = load_csv("innings_summary.csv")
    batting = load_csv("batting_summary.csv")
    bowling = load_csv("bowling_summary.csv")
    wickets = load_csv("all_wicket_events.csv")
    deliveries = load_csv("all_deliveries_v3.csv")

    if matches is not None:
        team_map = matches[["match_id", "team1", "team2"]].drop_duplicates("match_id")

        if bowling is not None and "batting_team" in bowling.columns:
            bowling = bowling.merge(team_map, on="match_id", how="left")
            bowling["bowling_team"] = np.where(
                bowling["batting_team"] == bowling["team1"],
                bowling["team2"],
                bowling["team1"],
            )

        if wickets is not None and "batting_team" in wickets.columns:
            wickets = wickets.merge(team_map, on="match_id", how="left")
            wickets["bowling_team"] = np.where(
                wickets["batting_team"] == wickets["team1"],
                wickets["team2"],
                wickets["team1"],
            )

    return {
        "matches": matches,
        "innings": innings,
        "batting": batting,
        "bowling": bowling,
        "wickets": wickets,
        "deliveries": deliveries,
    }


@st.cache_resource
def load_winner_model():
    model_path = BASE_DIR / "cricket_final_winner_model.pkl"
    if not model_path.exists():
        return None, "Model file cricket_final_winner_model.pkl not found."
    try:
        return joblib.load(model_path), None
    except Exception:
        try:
            with open(model_path, "rb") as f:
                return pickle.load(f), None
        except Exception as exc:
            return None, str(exc)


def get_all_teams(matches: pd.DataFrame) -> list[str]:
    if matches is None:
        return []
    teams = pd.concat([matches["team1"], matches["team2"]]).dropna().unique().tolist()
    return sorted(teams)