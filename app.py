"""
app.py - World Cup Predictor Dashboard
Run: python app.py   then open http://127.0.0.1:5000
"""
from flask import Flask, render_template, request, jsonify
import os, pandas as pd

app     = Flask(__name__)
BASE    = os.path.dirname(__file__)
MDL     = os.path.join(BASE, "model.pkl")

def all_teams():
    df = pd.read_csv(os.path.join(BASE, "data", "team_stats.csv"))
    return sorted(df["team"].tolist())

def model_info():
    if not os.path.exists(MDL): return None
    import pickle
    with open(MDL,"rb") as f: p = pickle.load(f)
    return {"accuracy": round(p["accuracy"]*100,1)}

@app.route("/")
def index():
    teams = all_teams()
    mi    = model_info()
    return render_template("index.html", teams=teams,
                           model_trained=mi is not None, model_info=mi or {})

@app.route("/predict", methods=["POST"])
def predict():
    if not os.path.exists(MDL):
        return jsonify({"error":"Model not trained. Run: python model.py"}), 400
    d = request.get_json()
    t1, t2 = d.get("team1"), d.get("team2")
    stage  = d.get("stage","Group")
    year   = d.get("year", 2026)
    if not t1 or not t2:
        return jsonify({"error":"Please select both teams."}), 400
    if t1 == t2:
        return jsonify({"error":"Please choose two different teams."}), 400
    try:
        from model import predict_match
        result = predict_match(t1, t2, stage, year)
        # Inject elo values for display
        import pickle
        with open(MDL,"rb") as f: payload = pickle.load(f)
        result["team1_elo"] = round(payload["elo"].get(t1, 1500))
        result["team2_elo"] = round(payload["elo"].get(t2, 1500))
        return jsonify(result)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": f"Error: {e}"}), 500

@app.route("/history")
def history():
    matches = pd.read_csv(os.path.join(BASE,"data","matches.csv"))
    teams   = pd.read_csv(os.path.join(BASE,"data","team_stats.csv"))
    # Only show teams that actually WON a World Cup — use real titles column
    champs  = teams[teams["titles"] > 0][["team","titles"]].sort_values("titles", ascending=False)
    return jsonify({
        "total_matches": len(matches),
        "champions": champs.to_dict("records"),
    })

if __name__ == "__main__":
    if not os.path.exists(MDL):
        print("="*50)
        print("WARNING: Run  python model.py  first!")
        print("="*50)
    print("\n⚽  World Cup Predictor starting...")
    print("   Open: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
