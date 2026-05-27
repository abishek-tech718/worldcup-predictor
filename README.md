# ⚽ World Cup 2026 Match Predictor

A machine learning project that predicts World Cup match outcomes using historical data from 1930 to 2022.

Built with Python, pandas, scikit-learn, and Flask.

---

## 📁 Project Structure

```
worldcup_predictor/
├── app.py              ← Flask web server (dashboard)
├── model.py            ← ML model training + prediction logic
├── requirements.txt    ← Python dependencies
├── model.pkl           ← Saved model (created after training)
├── data/
│   ├── matches.csv     ← Historical World Cup match results (1930–2022)
│   └── team_stats.csv  ← Team ratings, FIFA rank, attack/defense
└── templates/
    └── index.html      ← Dashboard UI
```

---

## 🚀 How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the model
```bash
python model.py
```
This reads the historical data, trains a Gradient Boosting classifier,
prints accuracy, and saves `model.pkl`.

### Step 3: Start the dashboard
```bash
python app.py
```

### Step 4: Open your browser
```
http://127.0.0.1:5000
```

---

## 🤖 How the Model Works

1. **Data**: 320+ real World Cup matches from 1930–2022
2. **Features used**:
   - FIFA ranking difference
   - Number of World Cup titles & finals appearances
   - Attack & defense ratings
   - Average goals scored/conceded
   - Tournament stage (Group, QF, SF, Final)
   - Whether teams are from the same region
3. **Algorithm**: Gradient Boosting Classifier (200 trees)
4. **Output**: Win probability for each team + draw probability + expected goals

---

## 📊 What the Dashboard Shows

- **Match Predictor**: Select any two teams, pick the stage, get probabilities
- **Expected Scoreline**: Estimated goals for each team
- **Team Comparison**: Side-by-side stats (FIFA rank, titles, attack/defense)
- **All-Time Champions**: Historical World Cup winners

---

## 🛠 Tech Stack

| Tool | Purpose |
|------|---------|
| pandas | Data loading & feature engineering |
| scikit-learn | GradientBoostingClassifier, train/test split, cross-validation |
| numpy | Numerical computations |
| Flask | Web server & REST API |
| HTML/CSS/JS | Dashboard frontend |

---

Made for FIFA World Cup 2026 🏆
