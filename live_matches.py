import requests
import streamlit as st

BASE_URL = "https://api.cricapi.com/v1/currentMatches"

@st.cache_data(ttl=30, show_spinner=False)
def fetch_current_matches(api_key: str):
    """Fetch current matches from CricketData.org. Cached for 30 seconds."""
    response = requests.get(
        BASE_URL,
        params={"apikey": api_key, "offset": 0},
        timeout=20
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "success":
        info = payload.get("info", {})
        reason = info.get("hitsLimit") and "API daily limit may have been reached."
        raise RuntimeError(payload.get("message") or reason or "API returned an unsuccessful response.")
    data = payload.get("data", [])
    return data if isinstance(data, list) else []

def get_match_label(match):
    teams = " vs ".join(match.get("teams", []))
    return f"{match.get('name') or teams} | {match.get('status','')}"

def _overs_to_float(value):
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return 0.0

def normalize_match(match):
    scores = match.get("score") or []
    innings = []
    for item in scores:
        ov = item.get("o", 0)
        ovf = _overs_to_float(ov)
        whole = int(ovf)
        # Cricket overs are represented as 17.4 (17 overs, 4 balls), not decimal 17.4 overs.
        balls = round((ovf - whole) * 10)
        normalized_overs = whole + balls/6
        innings.append({
            "team": str(item.get("inning", "Unknown innings")).replace(" Inning 1","").replace(" Inning 2",""),
            "runs": int(item.get("r", 0) or 0),
            "wickets": int(item.get("w", 0) or 0),
            "overs": str(ov),
            "overs_float": normalized_overs,
            "inning_label": str(item.get("inning", ""))
        })
    match_type = str(match.get("matchType", "")).lower()
    first = innings[0] if len(innings) >= 1 else None
    second = innings[1] if len(innings) >= 2 else None
    # The first and second entries in the score array represent innings order.
    return {
        "name": match.get("name", "Cricket match"),
        "venue": match.get("venue", ""),
        "status": match.get("status", ""),
        "match_type": match_type,
        "innings": innings,
        "first_innings": first,
        "second_innings": second
    }
