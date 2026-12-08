import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Cricket Analytics & Match Winner Dashboard",
    page_icon="🏏",
    layout="wide",
)

BASE_DIR = (
    os.path.dirname(os.path.abspath(_file_))
    if "_file_" in globals()
    else os.getcwd()
)
MODEL_FILE = os.path.join(BASE_DIR, "cricket_final_winner_model final.pkl")


def resolve_csv(candidates):
  for name in candidates:
    p = os.path.join(BASE_DIR, name)
    if os.path.exists(p):
      return p
  return None


def find_col(df, candidates):
  if df is None or df.empty:
    return None
  lower_map = {c.lower().strip(): c for c in df.columns}
  for cand in candidates:
    if cand.lower() in lower_map:
      return lower_map[cand.lower()]
  for c in df.columns:
    for cand in candidates:
      if cand.lower() in c.lower():
        return c
  return None


def find_all_cols(df, candidates):
  if df is None or df.empty:
    return []
  matched = []
  for c in df.columns:
    cl = c.lower()
    if any(cand.lower() in cl for cand in candidates):
      matched.append(c)
  return matched


@st.cache_data(show_spinner="सारा डेटा लोड हो रहा है...")
def load_datasets():
  specs = {
      "matches": ["match_summary final.csv", "match_summary.csv"],
      "innings": ["innings_summary final.csv", "innings_summary.csv"],
      "batting": ["batting_summary final.csv", "batting_summary.csv"],
      "bowling": ["bowling_summary final.csv", "bowling_summary.csv"],
      "wickets": ["all_wicket_events final.csv", "all_wicket_events.csv"],
      "h2h": ["head_to_head.csv", "head_to_head final.csv"],
      "form": ["recent_team_form.csv", "recent_team_form final.csv"],
      "deliveries": ["all_deliveries_v3.csv", "all_deliveries.csv"],
  }
  out = {}
  for key, cands in specs.items():
    path = resolve_csv(cands)
    if path:
      try:
        out[key] = pd.read_csv(path, low_memory=False)
      except Exception as e:
        out[key] = None
        st.warning(f"{os.path.basename(path)} पढ़ने में समस्या: {e}")
    else:
      out[key] = None
  return out


@st.cache_resource(show_spinner="ML मॉडल लोड हो रहा है...")
def load_winner_model():
  if not os.path.exists(MODEL_FILE):
    return None, "मॉडल फ़ाइल नहीं मिली। पहले train_winner_model.py चलाएँ।"
  try:
    with open(MODEL_FILE, "rb") as f:
      return pickle.load(f), None
  except Exception as e:
    return None, f"मॉडल लोड करने में एरर: {e}"


data = load_datasets()
model, model_err = load_winner_model()
matches_df = data["matches"]

st.title("🏏 Complete Cricket Analytics & Match Winner Dashboard")

if matches_df is None or matches_df.empty:
  st.error("match_summary final.csv या match_summary.csv नहीं मिली।")
  st.stop()

# Sidebar Filters
st.sidebar.header("🎛️ Global Filters")
filtered_matches = matches_df.copy()

year_col = find_col(filtered_matches, ["year", "season", "date"])
if year_col and year_col != "date":
  yrs = pd.to_numeric(filtered_matches[year_col], errors="coerce").dropna()
  if not yrs.empty:
    y_min, y_max = int(yrs.min()), int(yrs.max())
    sel_years = st.sidebar.slider("Year Range", y_min, y_max, (y_min, y_max))
    filtered_matches = filtered_matches[
        pd.to_numeric(filtered_matches[year_col], errors="coerce").between(
            sel_years[0], sel_years[1]
        )
    ]

mtype_col = find_col(filtered_matches, ["match_type", "format", "type"])
if mtype_col:
  mtypes = ["All"] + sorted(
      filtered_matches[mtype_col].dropna().astype(str).unique()
  )
  sel_type = st.sidebar.selectbox("Match Type", mtypes)
  if sel_type != "All":
    filtered_matches = filtered_matches[
        filtered_matches[mtype_col].astype(str) == sel_type
    ]

loaded_names = [k for k, v in data.items() if v is not None]
st.sidebar.caption(
    f"Loaded datasets ({len(loaded_names)}/8): {', '.join(loaded_names)}"
)

# Common Columns
t1_col = find_col(filtered_matches, ["team1", "team_1", "home_team"])
t2_col = find_col(filtered_matches, ["team2", "team_2", "away_team"])
win_col = find_col(filtered_matches, ["winner", "match_winner"])
ven_col = find_col(filtered_matches, ["venue", "ground", "city"])

teams_set = set()
for c in [t1_col, t2_col, win_col]:
  if c and c in filtered_matches.columns:
    teams_set.update(filtered_matches[c].dropna().astype(str).unique())

# Precompute Best Batter, Best Bowler & Best Fielder
best_batter_txt = "N/A"
best_batter_sub = ""
bat_df = data["batting"]
if bat_df is not None and not bat_df.empty:
  bp_col = find_col(bat_df, ["batter", "batsman", "player", "name"])
  br_col = find_col(bat_df, ["runs", "batsman_runs", "total_runs"])
  if bp_col and br_col:
    wb = bat_df.copy()
    wb[br_col] = pd.to_numeric(wb[br_col], errors="coerce").fillna(0)
    top_b1 = wb.groupby(bp_col, as_index=False)[br_col].sum().sort_values(br_col, ascending=False)
    if not top_b1.empty:
      best_batter_txt = str(top_b1.iloc[0][bp_col])
      best_batter_sub = f"{int(top_b1.iloc[0][br_col]):,} Runs"

best_bowler_txt = "N/A"
best_bowler_sub = ""
bowl_df = data["bowling"]
if bowl_df is not None and not bowl_df.empty:
  bwp_col = find_col(bowl_df, ["bowler", "player", "name"])
  bwk_col = find_col(bowl_df, ["wickets", "wkts", "w"])
  if bwp_col and bwk_col:
    wbw = bowl_df.copy()
    wbw[bwk_col] = pd.to_numeric(wbw[bwk_col], errors="coerce").fillna(0)
    top_bw1 = wbw.groupby(bwp_col, as_index=False)[bwk_col].sum().sort_values(bwk_col, ascending=False)
    if not top_bw1.empty:
      best_bowler_txt = str(top_bw1.iloc[0][bwp_col])
      best_bowler_sub = f"{int(top_bw1.iloc[0][bwk_col]):,} Wickets"

best_fielder_txt = "N/A"
best_fielder_sub = ""
wickets_df = data["wickets"]
deliv_df = data["deliveries"]
fielder_counts = pd.Series(dtype=float)

if wickets_df is not None and not wickets_df.empty:
  f_col = find_col(wickets_df, ["fielder", "fielders_involved", "caught_by", "stumped_by", "run_out_by"])
  if f_col:
    s_w = wickets_df[f_col].dropna().astype(str)
    s_w = s_w[s_w.str.strip() != ""]
    if not s_w.empty:
      fielder_counts = s_w.value_counts()

if fielder_counts.empty and deliv_df is not None and not deliv_df.empty:
  df_col = find_col(deliv_df, ["fielder", "fielders_involved", "caught_by"])
  if df_col:
    s_d = deliv_df[df_col].dropna().astype(str)
    s_d = s_d[s_d.str.strip() != ""]
    if not s_d.empty:
      fielder_counts = s_d.value_counts()

if fielder_counts.empty and bat_df is not None and not bat_df.empty:
  for fc in find_all_cols(bat_df, ["catch", "catches", "stumping", "run_out", "field"]):
    num_s = pd.to_numeric(bat_df[fc], errors="coerce").fillna(0)
    p_c = find_col(bat_df, ["player", "batter", "batsman", "name"])
    if p_c and num_s.sum() > 0:
      fielder_counts = bat_df.assign(_f=num_s).groupby(p_c)["_f"].sum().sort_values(ascending=False)
      break

if not fielder_counts.empty:
  best_fielder_txt = str(fielder_counts.index[0])
  best_fielder_sub = f"{int(fielder_counts.iloc[0]):,} Dismissals"

# Top KPI Strip
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("कुल मैच", f"{len(filtered_matches):,}")
k2.metric("टीमें", f"{len(teams_set):,}")
k3.metric(
    "वेन्यू / ग्राउंड",
    f"{filtered_matches[ven_col].nunique():,}" if ven_col else "N/A",
)
k4.metric(
    "बैटर एंट्रीज़",
    f"{len(data['batting']):,}" if data["batting"] is not None else "N/A",
)
k5.metric("ML मॉडल", "Ready ✅" if model is not None else "Unavailable ⚠️")

# Best Performers Strip (Best Batter, Best Bowler, Best Fielder)
b1, b2, b3 = st.columns(3)
b1.metric("🏏 Best Batter (Most Runs)", best_batter_txt, best_batter_sub or None)
b2.metric("🎯 Best Bowler (Most Wickets)", best_bowler_txt, best_bowler_sub or None)
b3.metric("🧤 Best Fielder (Most Dismissals)", best_fielder_txt, best_fielder_sub or None)

st.divider()

# All-in-one Tabs
(
    tab_pred,
    tab_tv,
    tab_h2h,
    tab_players,
    tab_match,
) = st.tabs([
    "🔮 Match Winner Predictor",
    "🏟️ Top Teams & Venues",
    "⚔️ Head-to-Head & Recent Form",
    "🏏 Best & Top Players (Bat/Bowl/Field)",
    "📈 Match, Innings & Wickets",
])

# 1. WINNER PREDICTOR
with tab_pred:
  st.subheader("🔮 Match Winner Predictor (Team 1 Win Probability)")
  if model is None:
    st.warning(f"मॉडल उपलब्ध नहीं है: {model_err}")
  else:
    all_teams = sorted(
        set(matches_df[t1_col].dropna().astype(str) if t1_col else [])
        | set(matches_df[t2_col].dropna().astype(str) if t2_col else [])
    ) or ["India", "Australia"]
    all_venues = (
        sorted(matches_df[ven_col].dropna().astype(str).unique())
        if ven_col
        else ["Melbourne Cricket Ground"]
    )

    c_a, c_b, c_c = st.columns(3)
    with c_a:
      team1 = st.selectbox("Team 1", all_teams, index=0, key="p_t1")
    with c_b:
      team2 = st.selectbox(
          "Team 2",
          all_teams,
          index=1 if len(all_teams) > 1 else 0,
          key="p_t2",
      )
    with c_c:
      venue = st.selectbox("Venue", all_venues, index=0, key="p_ven")

    c_d, c_e, c_f = st.columns(3)
    with c_d:
      overs = st.number_input(
          "Overs", min_value=5, max_value=50, value=20, step=1, key="p_ov"
      )
    with c_e:
      balls_per_over = st.number_input(
          "Balls per Over", min_value=4, max_value=8, value=6, step=1, key="p_bpo"
      )
    with c_f:
      year = st.number_input(
          "Year", min_value=1900, max_value=2030, value=2026, step=1, key="p_yr"
      )

    med_runs = (
        float(pd.to_numeric(matches_df["win_by_runs"], errors="coerce").median())
        if "win_by_runs" in matches_df.columns
        else 0.0
    )
    med_wkts = (
        float(pd.to_numeric(matches_df["win_by_wickets"], errors="coerce").median())
        if "win_by_wickets" in matches_df.columns
        else 0.0
    )

    if st.button("Predict Winner", type="primary"):
      if team1 == team2:
        st.warning("कृपया Team 1 और Team 2 के लिए अलग-अलग टीमें चुनें।")
      else:
        input_df = pd.DataFrame([{
            "team1": team1,
            "team2": team2,
            "venue": venue,
            "overs": overs,
            "balls_per_over": balls_per_over,
            "win_by_runs": 0.0 if np.isnan(med_runs) else med_runs,
            "win_by_wickets": 0.0 if np.isnan(med_wkts) else med_wkts,
            "year": year,
        }])
        try:
          pred = model.predict(input_df)[0]
          if hasattr(model, "predict_proba"):
            proba_t1 = float(model.predict_proba(input_df)[0][1])
            proba_t2 = 1.0 - proba_t1
            m1, m2 = st.columns(2)
            m1.metric(f"{team1} Win Prob", f"{proba_t1 * 100:.1f}%")
            m2.metric(f"{team2} Win Prob", f"{proba_t2 * 100:.1f}%")
          predicted_winner = team1 if int(pred) == 1 else team2
          st.success(f"अनुमानित विजेता (Model Prediction): *{predicted_winner}*")
        except Exception as e:
          st.error(f"प्रेडिक्शन चलाने में एरर आया: {e}")

# 2. TOP TEAMS & VENUES
with tab_tv:
  st.subheader("🏟️ Top Teams & Venue Performance")
  col1, col2 = st.columns(2)
  with col1:
    if win_col:
      st.markdown("*Top 15 Teams by Wins*")
      win_counts = filtered_matches[win_col].dropna().value_counts().head(15)
      st.bar_chart(win_counts)
      st.dataframe(win_counts.reset_index(), use_container_width=True)
  with col2:
    if ven_col:
      st.markdown("*Top 15 Venues by Matches*")
      ven_counts = filtered_matches[ven_col].dropna().value_counts().head(15)
      st.bar_chart(ven_counts)
      st.dataframe(ven_counts.reset_index(), use_container_width=True)

  toss_col = find_col(filtered_matches, ["toss_decision"])
  if toss_col:
    st.divider()
    st.markdown("*Toss Decision Breakdown*")
    st.bar_chart(filtered_matches[toss_col].dropna().value_counts())

  if year_col and year_col != "date":
    st.divider()
    st.markdown("*Matches Per Year*")
    yr_s = (
        pd.to_numeric(filtered_matches[year_col], errors="coerce")
        .dropna()
        .astype(int)
    )
    if not yr_s.empty:
      st.line_chart(yr_s.value_counts().sort_index())

# 3. HEAD-TO-HEAD & RECENT FORM
with tab_h2h:
  st.subheader("⚔️ Head-to-Head Record & Recent Form")
  team_opts = sorted(teams_set) if teams_set else ["India", "Australia"]
  ca, cb = st.columns(2)
  with ca:
    t_a = st.selectbox("Team A", team_opts, index=0, key="h_a")
  with cb:
    t_b = st.selectbox(
        "Team B",
        team_opts,
        index=1 if len(team_opts) > 1 else 0,
        key="h_b",
    )

  if t_a != t_b and t1_col and t2_col:
    h2h_sub = matches_df[
        (
            (matches_df[t1_col].astype(str) == t_a)
            & (matches_df[t2_col].astype(str) == t_b)
        )
        | (
            (matches_df[t1_col].astype(str) == t_b)
            & (matches_df[t2_col].astype(str) == t_a)
        )
    ]
    w_a = (
        int((h2h_sub[win_col].astype(str) == t_a).sum()) if win_col else 0
    )
    w_b = (
        int((h2h_sub[win_col].astype(str) == t_b).sum()) if win_col else 0
    )
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("कुल भिड़ंत", len(h2h_sub))
    s2.metric(f"{t_a} Wins", w_a)
    s3.metric(f"{t_b} Wins", w_b)
    s4.metric("Other / Tie / NR", max(0, len(h2h_sub) - w_a - w_b))
    if not h2h_sub.empty:
      st.dataframe(h2h_sub.tail(25), use_container_width=True)

  if data["h2h"] is not None and not data["h2h"].empty:
    st.divider()
    st.markdown("*head_to_head.csv*")
    st.dataframe(data["h2h"].head(30), use_container_width=True)

  st.divider()
  st.markdown("*🔥 Recent Form*")
  if data["form"] is not None and not data["form"].empty:
    st.dataframe(data["form"].head(30), use_container_width=True)
  elif t1_col and t2_col:
    for tm in [t_a, t_b]:
      rec = matches_df[
          (matches_df[t1_col].astype(str) == tm)
          | (matches_df[t2_col].astype(str) == tm)
      ].tail(8)
      if not rec.empty:
        st.markdown(f"*Last {len(rec)} Matches — {tm}*")
        st.dataframe(rec, use_container_width=True)

# 4. BEST & TOP PLAYERS (BATSMEN, BOWLERS & FIELDER)
with tab_players:
  st.subheader("🏆 Best Batter, Best Bowler & Best Fielder + Top Lists")
  p1, p2, p3 = st.columns(3)
  p1.success(f"*Best Batter:* {best_batter_txt} ({best_batter_sub or 'N/A'})")
  p2.info(f"*Best Bowler:* {best_bowler_txt} ({best_bowler_sub or 'N/A'})")
  p3.warning(f"*Best Fielder:* {best_fielder_txt} ({best_fielder_sub or 'N/A'})")

  st.divider()
  b_col, bw_col = st.columns(2)

  with b_col:
    st.markdown("*Top 15 Run Scorers*")
    if bat_df is not None and not bat_df.empty:
      p_col = find_col(bat_df, ["batter", "batsman", "player", "name"])
      r_col = find_col(bat_df, ["runs", "batsman_runs", "total_runs"])
      bl_col = find_col(bat_df, ["balls", "balls_faced", "bf"])
      if p_col and r_col:
        wbat = bat_df.copy()
        wbat[r_col] = pd.to_numeric(wbat[r_col], errors="coerce").fillna(0)
        if bl_col:
          wbat[bl_col] = pd.to_numeric(wbat[bl_col], errors="coerce").fillna(0)
          grp_b = wbat.groupby(p_col, as_index=False).agg(
              Total_Runs=(r_col, "sum"),
              Balls=(bl_col, "sum"),
              Innings=(r_col, "count"),
          )
          grp_b["Strike_Rate"] = np.where(
              grp_b["Balls"] > 0,
              (grp_b["Total_Runs"] / grp_b["Balls"]) * 100,
              0.0,
          ).round(2)
          top_b = grp_b.sort_values("Total_Runs", ascending=False).head(15)
          st.bar_chart(top_b.set_index(p_col)["Total_Runs"])
          st.dataframe(top_b, use_container_width=True)
        else:
          top_b = (
              wbat.groupby(p_col, as_index=False)[r_col]
              .sum()
              .sort_values(r_col, ascending=False)
              .head(15)
          )
          st.bar_chart(top_b.set_index(p_col)[r_col])
          st.dataframe(top_b, use_container_width=True)
      else:
        st.dataframe(bat_df.head(20), use_container_width=True)
    else:
      st.info("Batting summary CSV नहीं मिली।")

  with bw_col:
    st.markdown("*Top 15 Wicket Takers*")
    if bowl_df is not None and not bowl_df.empty:
      bw_p = find_col(bowl_df, ["bowler", "player", "name"])
      wk_c = find_col(bowl_df, ["wickets", "wkts", "w"])
      rc_c = find_col(bowl_df, ["runs", "runs_conceded", "conceded"])
      ov_c = find_col(bowl_df, ["overs", "ov"])
      if bw_p and wk_c:
        wbw = bowl_df.copy()
        wbw[wk_c] = pd.to_numeric(wbw[wk_c], errors="coerce").fillna(0)
        if rc_c and ov_c:
          wbw[rc_c] = pd.to_numeric(wbw[rc_c], errors="coerce").fillna(0)
          wbw[ov_c] = pd.to_numeric(wbw[ov_c], errors="coerce").fillna(0)
          grp_bw = wbw.groupby(bw_p, as_index=False).agg(
              Total_Wickets=(wk_c, "sum"),
              Runs_Conceded=(rc_c, "sum"),
              Overs=(ov_c, "sum"),
              Spells=(wk_c, "count"),
          )
          grp_bw["Economy"] = np.where(
              grp_bw["Overs"] > 0,
              grp_bw["Runs_Conceded"] / grp_bw["Overs"],
              0.0,
          ).round(2)
          top_bw = grp_bw.sort_values("Total_Wickets", ascending=False).head(15)
          st.bar_chart(top_bw.set_index(bw_p)["Total_Wickets"])
          st.dataframe(top_bw, use_container_width=True)
        else:
          top_bw = (
              wbw.groupby(bw_p, as_index=False)[wk_c]
              .sum()
              .sort_values(wk_c, ascending=False)
              .head(15)
          )
          st.bar_chart(top_bw.set_index(bw_p)[wk_c])
          st.dataframe(top_bw, use_container_width=True)
      else:
        st.dataframe(bowl_df.head(20), use_container_width=True)
    else:
      st.info("Bowling summary CSV नहीं मिली।")

  st.divider()
  st.markdown("*🧤 Top 15 Fielders (Catches / Stumpings / Run-Outs)*")
  if not fielder_counts.empty:
    top_f = fielder_counts.head(15).reset_index()
    top_f.columns = ["Fielder", "Dismissals"]
    st.bar_chart(top_f.set_index("Fielder")["Dismissals"])
    st.dataframe(top_f, use_container_width=True)
  else:
    st.info("डेटासेट्स में फ़ील्डर कॉलम (fielder / fielders_involved) नहीं मिला।")

# 5. MATCH, INNINGS, WICKETS & DELIVERIES
with tab_match:
  st.subheader("📈 Match, Innings, Wicket Events & Deliveries")
  st.markdown("*Match Summary Sample*")
  st.dataframe(filtered_matches.head(25), use_container_width=True)

  if data["innings"] is not None and not data["innings"].empty:
    st.divider()
    st.markdown("*Innings Summary*")
    st.dataframe(data["innings"].head(30), use_container_width=True)

  if data["wickets"] is not None and not data["wickets"].empty:
    st.divider()
    st.markdown("*Wicket Dismissals Breakdown*")
    w_df = data["wickets"]
    k_col = find_col(w_df, ["kind", "dismissal", "wicket_type", "wicket"])
    if k_col:
      st.bar_chart(w_df[k_col].dropna().value_counts().head(12))
    st.dataframe(w_df.head(30), use_container_width=True)

  if data["deliveries"] is not None and not data["deliveries"].empty:
    st.divider()
    st.markdown("*Ball-by-Ball Deliveries Sample*")
    st.caption(f"कुल डिलीवरी पंक्तियाँ: {len(data['deliveries']):,}")
    st.dataframe(data["deliveries"].head(25), use_container_width=True)