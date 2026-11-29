from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, classification_report

DATA_DIRS = [Path("data/ipl_json")]
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
FEATURES = [
    "runs_scored", "wickets_lost", "balls_remaining", "runs_required",
    "target", "current_run_rate", "required_run_rate", "wickets_remaining"
]

def get_delivery_rows(path):
    try:
        match = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    info = match.get("info", {})
    if str(info.get("overs", 20)) != "20":
        return []
    innings = match.get("innings", [])
    if len(innings) < 2:
        return []
    first = innings[0]
    second = innings[1]
    first_runs = sum(
        int(d.get("runs", {}).get("total", 0))
        for over in first.get("overs", []) for d in over.get("deliveries", [])
    )
    target = first_runs + 1
    second_team = second.get("team", "")
    first_team = first.get("team", "")
    rows = []
    runs = 0
    wickets = 0
    legal_balls = 0
    # Label is determined by the completed match result, not by the current snapshot.
    for over in second.get("overs", []):
        over_number = int(over.get("over", 0))
        for delivery in over.get("deliveries", []):
            runs += int(delivery.get("runs", {}).get("total", 0))
            extras = delivery.get("extras", {})
            is_wide = "wides" in extras
            is_no_ball = "noballs" in extras
            if not is_wide and not is_no_ball:
                legal_balls += 1
            wickets += len(delivery.get("wickets", []))
            balls_remaining = max(0, 120 - legal_balls)
            required = max(0, target - runs)
            overs_completed = legal_balls / 6
            crr = runs / overs_completed if overs_completed else 0.0
            rrr = required / (balls_remaining / 6) if balls_remaining else 0.0
            rows.append({
                "match_id": path.stem,
                "runs_scored": runs,
                "wickets_lost": min(wickets, 10),
                "balls_remaining": balls_remaining,
                "runs_required": required,
                "target": target,
                "current_run_rate": crr,
                "required_run_rate": rrr,
                "wickets_remaining": max(0, 10-wickets)
            })
            if runs >= target or wickets >= 10 or legal_balls >= 120:
                break
        if runs >= target or wickets >= 10 or legal_balls >= 120:
            break
    if not rows:
        return []
    # Cricsheet outcome winner field is preferred; tie/no-result matches are skipped.
    outcome = info.get("outcome", {})
    winner = outcome.get("winner")
    if winner == second_team:
        label = 1
    elif winner == first_team:
        label = 0
    else:
        return []
    for row in rows:
        row["won"] = label
    return rows

def main():
    paths = []
    for folder in DATA_DIRS:
        if folder.exists():
            paths.extend(folder.glob("*.json"))
    if not paths:
        raise SystemExit("No Cricsheet JSON files found. Run: python download_dataset.py")
    records = []
    for i, path in enumerate(paths, 1):
        records.extend(get_delivery_rows(path))
        if i % 250 == 0:
            print(f"Processed {i}/{len(paths)} matches...")
    data = pd.DataFrame(records)
    if data.empty or data["won"].nunique() < 2:
        raise SystemExit("Not enough completed T20 matches with decisive outcomes. Check dataset.")
    X = data[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    y = data["won"].astype(int)
    groups = data["match_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    base = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    # Calibrate probabilities using only the training partition.
    model = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=3)
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    predictions = (probabilities >= 0.5).astype(int)
    print(f"Training rows: {len(train_idx):,} | Test rows: {len(test_idx):,}")
    print(f"Match files: {len(paths):,}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"Log loss: {log_loss(y_test, probabilities, labels=[0,1]):.4f}")
    print(f"Brier score: {brier_score_loss(y_test, probabilities):.4f}")
    print(classification_report(y_test, predictions, zero_division=0))
    artifact = {"model": model, "features": FEATURES, "target_definition": "1 = team batting second eventually won"}
    joblib.dump(artifact, MODEL_DIR / "boundaryiq_model.joblib")
    # Save test metrics for the dashboard/report.
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "log_loss": float(log_loss(y_test, probabilities, labels=[0,1])),
        "brier_score": float(brier_score_loss(y_test, probabilities))
    }
    Path("model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved models/boundaryiq_model.joblib and model_metrics.json")

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
