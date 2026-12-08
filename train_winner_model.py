
import os, pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

csv_path = next((f for f in ["match_summary final.csv", "match_summary.csv"] if os.path.exists(f)), None)
if not csv_path:
    raise FileNotFoundError("match_summary final.csv या match_summary.csv नहीं मिली।")

df = pd.read_csv(csv_path, low_memory=False)
print("Loaded:", csv_path, "Shape:", df.shape)
print("Columns:", list(df.columns))

w_cols = [c for c in df.columns if "winner" in c.lower() or "win" in c.lower()]
t1_cols = [c for c in df.columns if c.lower() in ["team1", "team_1", "batting_team"]]
t2_cols = [c for c in df.columns if c.lower() in ["team2", "team_2", "bowling_team"]]
v_cols = [c for c in df.columns if "venue" in c.lower() or "city" in c.lower()]

if w_cols and t1_cols:
    w_col, t1_col = w_cols[0], t1_cols[0]
    t2_col = t2_cols[0] if t2_cols else None
    work = df.dropna(subset=[w_col, t1_col]).copy()
    work["target_team1_win"] = (work[w_col].astype(str).str.strip() == work[t1_col].astype(str).str.strip()).astype(int)

    cat_cols = [t1_col] + ([t2_col] if t2_col else []) + ([v_cols[0]] if v_cols else [])
    num_cols = [c for c in work.select_dtypes(include=[np.number]).columns if c != "target_team1_win" and "id" not in c.lower()]

    X = work[cat_cols + num_cols].copy()
    y = work["target_team1_win"].copy()

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    clf = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None)
    clf.fit(X_tr, y_tr)

    preds = clf.predict(X_te)
    probs = clf.predict_proba(X_te)[:, 1]
    print("Accuracy:", round(accuracy_score(y_te, preds), 4))
    if y_te.nunique() > 1:
        print("ROC-AUC:", round(roc_auc_score(y_te, probs), 4))

    out_path = "cricket_final_winner_model final.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(clf, f, protocol=pickle.HIGHEST_PROTOCOL)
    print("Saved:", out_path)
    print("Features:", list(X.columns))
else:
    print("सही कॉलम नहीं मिले। कृपया सुनिश्चित करें कि मैच समरी डेटा में 'winner' और 'team1' कॉलम मौजूद हैं।")