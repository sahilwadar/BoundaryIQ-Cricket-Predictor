# BoundaryIQ — Cricket Win Probability Prediction

A Streamlit academic prototype that predicts the probability of the team batting second winning a T20 chase. It supports:
- Historical training using Cricsheet JSON ball-by-ball files
- Random Forest classifier with sigmoid probability calibration
- Match-level train/test split to reduce leakage between deliveries from the same match
- Live score snapshots from CricketData.org / CricAPI
- Manual prediction mode for demonstration when no match is live

## 1. Requirements
- Python 3.10–3.12 recommended
- Internet connection for dataset and live API download
- A CricketData.org API key for live scores

## 2. Install
Open a terminal inside the extracted `BoundaryIQ_Live` folder:

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install packages:
```bash
pip install -r requirements.txt
```

## 3. Download Cricsheet data
```bash
python download_dataset.py
```
The script downloads the IPL JSON archive into `data/ipl_json/`. The dataset is not bundled in this ZIP because it is large and should be downloaded from its source. Cricsheet downloads: https://cricsheet.org/downloads/

## 4. Train the model
```bash
python train_model.py
```
This creates:
- `models/boundaryiq_model.joblib`
- `model_metrics.json`

The training script uses only completed T20 matches with a decisive winner. It creates one row per delivery in the second innings. The label is 1 when the team batting second eventually won and 0 when it lost. The train/test split is grouped by match ID.

Do not claim a fixed accuracy before running the script. Use the metrics printed by your own training run.

## 5. Configure live cricket scores
1. Create an account at https://cricketdata.org/signup.aspx
2. Copy the API key from your account dashboard.
3. Copy `.env.example` to a new file named `.env`.
4. Replace the placeholder with your key:

```text
CRICKET_API_KEY=your_real_key_here
```

5. Run the app:

```bash
streamlit run app.py
```

The live dashboard refreshes the current match list approximately every 15 minutes by default (to help conserve the provider's free API quota) (subject to API quota). The app calls the provider's current matches endpoint:
`https://api.cricapi.com/v1/currentMatches?apikey=YOUR_KEY&offset=0`

The provider documents current matches as a list containing match name, match type, status, teams and score entries (runs, wickets, overs, innings). Its free account currently advertises a daily request limit; check the provider's latest plan and quota before your demo:
- API guide: https://cricketdata.org/how-to-use-cricket-data-api.aspx
- Live score setup: https://cricketdata.org/live-cricket-score-api/
- Pricing/limits: https://cricketdata.org/pricing/

## 6. Run
```bash
streamlit run app.py
```

In the sidebar select:
- **Live Match** to fetch current score snapshots
- **Manual Prediction** to enter a second-innings match state yourself
- **About & Setup** to explain the pipeline

## 7. How the live prediction works
The API returns the current score snapshot. BoundaryIQ reads the first innings score to calculate target = first-innings runs + 1. It reads the second innings score to calculate:
- runs scored
- wickets lost
- balls remaining
- runs required
- current run rate
- required run rate
- wickets remaining

These values are passed to the trained model. The model returns the estimated probability that the chasing team wins. The other team's probability is 1 minus that value.

## 8. Important limitations — explain honestly in the viva
- Live score coverage and update timing depend on the API provider.
- The API score endpoint provides score snapshots; it may not provide every ball or all contextual information.
- The model is trained on historical IPL T20 data in this starter package. It should not be described as trained on every cricket format.
- This is a second-innings chase model. It does not currently predict first-innings outcomes.
- Team strength, player form, pitch, weather, toss and venue are not included unless added to the training features.
- A prediction is an estimate, not a certainty.
- If there is no live match or API key, use Manual Prediction and clearly identify it as a manual demonstration, not a live feed.

## 9. Project structure
```text
BoundaryIQ_Live/
├── app.py
├── cricket_model.py
├── live_matches.py
├── download_dataset.py
├── train_model.py
├── requirements.txt
├── .env.example
├── README.md
├── data/
└── models/
```

## 10. Suggested viva explanation
"BoundaryIQ is a T20 cricket win-probability prediction system. We train a Random Forest classifier on historical Cricsheet ball-by-ball data. During a live match, the application fetches the latest score snapshot through a cricket data API. It calculates the target, runs required, balls remaining, wickets and run rates. These features are sent to our trained and calibrated model, which estimates the chasing team's winning probability. Streamlit displays the score and probability in an interactive dashboard."
