from flask import Flask, render_template, request
import pandas as pd
from ml_model import train_and_predict
import json

app = Flask(__name__)

# In-memory storage for hackathon simplicity
data = []

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    risk_reason = None
    
    if request.method == "POST":
        try:
            # Parse form data
            entry = {
                "type": request.form["type"],
                "category": request.form["category"],
                "amount": float(request.form["amount"]),
                "status": request.form["status"],
                "age": request.form["age"],
                "device": request.form["device"],
                "network": request.form["network"]
            }

            # 1. Add to dataset
            data.append(entry)
            
            # 2. Train & Predict (on the fly!)
            df = pd.DataFrame(data)
            
            # We predict the risk of the JUST entered transaction (as a post-analysis) 
            # OR we could interpret this as "What would be the risk of a similar future transaction?"
            # For the demo flow, let's predict the risk of the current parameters *as if* we were checking it before approval
            # using the data we had (excluding current? or including? Including makes sense for "learning")
            
            # Actually, usually you predict BEFORE knowing the status. 
            # But here the user enters status. So let's frame the prediction as:
            # "AI Analysis of this parameters:"
            
            ml_prob, ml_reason = train_and_predict(
                df, # training on all data
                {
                    "amount": entry["amount"],
                    "device": entry["device"],
                    "network": entry["network"]
                }
            )

            if ml_prob is not None:
                if ml_prob > 50:
                    prediction = f"⚠ High Failure Risk: {ml_prob}%"
                else:
                    prediction = f"✅ Low Failure Risk: {ml_prob}%"
                risk_reason = ml_reason
            else:
                prediction = "⚪ " + ml_reason # Not enough data message

        except Exception as e:
            print("Error processing:", e)

    # Prepare Data for Dashboard
    df = pd.DataFrame(data)
    total = len(df)
    
    avg_amount = 0
    failure_rate = 0
    device_labels = []
    device_values = []

    if total > 0:
        avg_amount = round(df["amount"].mean(), 2)
        failure_rate = round((df["status"] == "FAILED").mean() * 100, 2)
        
        # Prepare Chart Data
        # Group by Device -> Calculate Failure Rate
        device_stats = (
            df.groupby("device")["status"]
            .apply(lambda x: (x == "FAILED").mean() * 100)
            .round(2)
        )
        device_labels = list(device_stats.index)
        device_values = list(device_stats.values)

    return render_template(
        "index.html",
        total=total,
        avg=avg_amount,
        failure=failure_rate,
        prediction=prediction,
        reason=risk_reason,
        device_labels=json.dumps(device_labels),
        device_values=json.dumps(device_values),
        recent_transactions=data[-5:] # Show last 5
    )

if __name__ == "__main__":
    app.run(debug=True, port=8000)
