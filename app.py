import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from dotenv import load_dotenv
from live_matches import fetch_current_matches, normalize_match, get_match_label
from cricket_model import load_model, predict_win_probability, FEATURE_COLUMNS

load_dotenv()
st.set_page_config(page_title="BoundaryIQ | Cricket Analytics", page_icon="🏏", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#f7f5ff 0%,#ffffff 55%,#f1edff 100%); color:#211b35;}
.block-container {padding-top:1.5rem; max-width:1250px;}
.hero {background:linear-gradient(110deg,#38206f,#6844ad); padding:26px 30px; border-radius:18px; color:white; margin-bottom:20px;}
.hero h1 {color:white; margin:0; font-size:2.25rem;}
.hero p {color:#eee7ff; margin:6px 0 0 0;}
.metric-card {background:white; border:1px solid #e7e0f5; border-radius:14px; padding:16px;}
.small-muted {color:#6f6680; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🏏 BoundaryIQ</h1><p>Cricket Win Probability Prediction • Machine Learning Analytics</p></div>', unsafe_allow_html=True)
st.caption("Live scores are supplied by CricketData.org (CricAPI). Predictions are estimates from the locally trained model, not betting advice.")

with st.sidebar:
    st.header("Navigation")
    mode = st.radio("Choose mode", ["Live Match", "Manual Prediction", "About & Setup"])
    st.divider()
    st.markdown("**Model:** Random Forest + probability calibration")
    st.markdown("**Training data:** Cricsheet T20 JSON")

model, model_message = load_model()
if model is None:
    st.warning(model_message)
    st.info("Run `python train_model.py` after downloading the Cricsheet dataset. You can still explore the dashboard, but predictions need a trained model.")

def show_prediction(pred):
    a,b = st.columns(2)
    with a:
        st.metric("Batting team's win probability", f"{pred*100:.1f}%")
    with b:
        st.metric("Bowling team's win probability", f"{(1-pred)*100:.1f}%")
    fig = go.Figure(go.Bar(
        x=[pred*100,(1-pred)*100], y=["Batting team","Bowling team"],
        orientation="h", marker_color=["#6844ad","#b7a5d8"],
        text=[f"{pred*100:.1f}%",f"{(1-pred)*100:.1f}%"], textposition="inside"
    ))
    fig.update_layout(title="Estimated match win probability", xaxis_title="Probability (%)",
                      xaxis=dict(range=[0,100]), height=260, margin=dict(l=10,r=10,t=45,b=25),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

if mode == "Live Match":
    st_autorefresh(interval=900_000, key="boundaryiq_live_refresh")
    st.subheader("Live match centre")
    api_key = os.getenv("CRICKET_API_KEY", "").strip()
    if not api_key:
        st.error("API key not configured. Add CRICKET_API_KEY to your .env file. See README.md → Live API setup.")
        st.markdown("[Create a free CricketData.org account](https://cricketdata.org/signup.aspx)")
    else:
        if st.button("↻ Refresh live scores", type="primary"):
            st.cache_data.clear()
        try:
            matches = fetch_current_matches(api_key)
            if not matches:
                st.info("No current matches were returned by the provider. Try refreshing later.")
            else:
                labels = [get_match_label(m) for m in matches]
                selected = st.selectbox("Select a current match", range(len(matches)), format_func=lambda i: labels[i])
                raw = matches[selected]
                details = normalize_match(raw)
                st.markdown(f"### {details['name']}")
                st.caption(f"{details.get('venue','Venue not provided')} • {details.get('status','Status not provided')}")
                if details["innings"]:
                    score_cols = st.columns(len(details["innings"]))
                    for i,inn in enumerate(details["innings"]):
                        with score_cols[i]:
                            st.metric(inn["team"] or f"Innings {i+1}", f"{inn['runs']}/{inn['wickets']}", f"{inn['overs']} overs")
                else:
                    st.info("Score details are not available for this match yet.")
                if details["match_type"] != "t20":
                    st.info("The current trained model is intended for T20 second-innings predictions.")
                elif not details.get("second_innings"):
                    st.info("Win probability will be available when the second innings starts and the API supplies its score.")
                elif model is None:
                    st.warning("Train the model first to enable live predictions.")
                else:
                    live = details["second_innings"]
                    first = details["first_innings"]
                    target = first["runs"] + 1
                    overs_float = live["overs_float"]
                    balls_bowled = min(120, int(overs_float)*6 + round((overs_float-int(overs_float))*10))
                    balls_remaining = max(0,120-balls_bowled)
                    runs_required = max(0,target-live["runs"])
                    if balls_remaining == 0 or live["wickets"] >= 10:
                        st.info("The innings appears complete. Live win probability is not shown for a completed innings.")
                    else:
                        features = {
                            "runs_scored": live["runs"], "wickets_lost": live["wickets"],
                            "balls_remaining": balls_remaining, "runs_required": runs_required,
                            "target": target, "current_run_rate": live["runs"]/(balls_bowled/6) if balls_bowled else 0.0,
                            "required_run_rate": (runs_required/(balls_remaining/6)) if balls_remaining else 0.0,
                            "wickets_remaining": 10-live["wickets"]
                        }
                        st.markdown("#### Live match situation")
                        x1,x2,x3,x4 = st.columns(4)
                        x1.metric("Target", target)
                        x2.metric("Runs required", runs_required)
                        x3.metric("Balls remaining", balls_remaining)
                        x4.metric("Wickets remaining", 10-live["wickets"])
                        pred = predict_win_probability(model, features)
                        show_prediction(pred)
                        st.caption("The probability is generated from the latest score snapshot. Refresh to update it. Provider update frequency and API limits apply.")
        except Exception as e:
            st.error(f"Could not load live match data: {e}")
            st.caption("Check your API key, internet connection and daily API quota.")

elif mode == "Manual Prediction":
    st.subheader("Manual T20 second-innings prediction")
    st.write("Use this mode to test the trained model with a hypothetical or known match situation.")
    c1,c2,c3 = st.columns(3)
    runs = c1.number_input("Current runs", min_value=0, max_value=400, value=120)
    wickets = c2.number_input("Wickets lost", min_value=0, max_value=10, value=4)
    overs = c3.number_input("Overs completed", min_value=0.0, max_value=20.0, value=15.0, step=0.1)
    target = st.number_input("Target score", min_value=1, max_value=400, value=175)
    balls_bowled = min(120, int(overs)*6 + round((overs-int(overs))*10))
    balls_left = max(0,120-balls_bowled)
    required = max(0,target-runs)
    st.write(f"**Runs required:** {required}  |  **Balls remaining:** {balls_left}")
    if st.button("Predict win probability", type="primary"):
        if model is None:
            st.error("Train the model first.")
        elif balls_left <= 0 or wickets >= 10:
            st.warning("The innings is complete; enter an active innings situation.")
        else:
            f = {"runs_scored":runs,"wickets_lost":wickets,"balls_remaining":balls_left,
                 "runs_required":required,"target":target,
                 "current_run_rate":runs/(balls_bowled/6) if balls_bowled else 0,
                 "required_run_rate":required/(balls_left/6) if balls_left else 0,
                 "wickets_remaining":10-wickets}
            show_prediction(predict_win_probability(model,f))

else:
    st.subheader("About BoundaryIQ")
    st.markdown("""
**Objective:** Estimate the batting team's chance of winning a T20 chase from the current match state.

**Workflow**
1. Historical Cricsheet JSON data is downloaded and converted into ball-by-ball match states.
2. Features are extracted: score, wickets, balls remaining, target, runs required, current run rate and required run rate.
3. A Random Forest classifier is trained using a match-level train/test split.
4. Probability calibration is applied to improve the reliability of probability estimates.
5. The Streamlit dashboard accepts manual inputs or current score snapshots from a live cricket API.

**Important limitation:** The live API returns score snapshots. The model's training distribution, data coverage, and API score freshness affect prediction quality. This is an academic prototype, not a guaranteed forecast.
""")
    st.markdown("**Useful commands**")
    st.code("pip install -r requirements.txt\npython download_dataset.py\npython train_model.py\nstreamlit run app.py", language="bash")
    st.markdown("[Cricsheet downloads](https://cricsheet.org/downloads/) • [CricketData API documentation](https://cricketdata.org/how-to-use-cricket-data-api.aspx)")
