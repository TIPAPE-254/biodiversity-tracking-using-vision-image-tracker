
import os
import pandas as pd
from flask import Flask, render_template
import numpy as np
from collections import Counter

app = Flask(__name__, static_folder='static', template_folder='templates')

def compute_metrics(df):
    # Species richness
    richness = df['species'].nunique() if not df.empty else 0
    # Shannon diversity index
    counts = df['species'].value_counts()
    proportions = counts / counts.sum() if counts.sum() > 0 else []
    shannon = -np.sum([p * np.log(p) for p in proportions]) if len(proportions) > 0 else 0
    return richness, round(shannon, 2)

def get_daily_counts(df):
    if df.empty:
        return "<p>No data</p>"
    df['date'] = pd.to_datetime(df['timestamp'], unit='s').dt.date
    pivot = pd.pivot_table(df, index='date', columns='species', values='confidence', aggfunc='count', fill_value=0)
    return pivot.to_html(classes='table table-striped', border=0)

def get_alerts(df):
    # Example: alert if any species is 'rhino' or 'lion' (customize as needed)
    alerts = []
    if not df.empty:
        if (df['species'].str.lower() == 'rhino').any():
            alerts.append('CRITICAL: Rhino detected!')
        if (df['species'].str.lower() == 'lion').any():
            alerts.append('HIGH: Lion detected!')
    return alerts

@app.route("/")
def dashboard():
    file = "predictions_log.csv"
    if os.path.exists(file):
        df = pd.read_csv(file)
        if not df.empty:
            richness, shannon = compute_metrics(df)
            daily_counts = get_daily_counts(df)
            alerts = get_alerts(df)
            geojson = [
                {
                    'lat': float(row['lat']),
                    'lon': float(row['lon']),
                    'species': row['species'],
                    'confidence': row['confidence'],
                    'timestamp': row['timestamp']
                }
                for _, row in df.iterrows()
                if not pd.isnull(row['lat']) and not pd.isnull(row['lon'])
            ]
            return render_template(
                "dashboard_flask.html",
                predictions=df.to_dict(orient="records"),
                richness=richness,
                shannon=shannon,
                daily_counts=daily_counts,
                alerts=alerts,
                geojson=geojson
            )
    # If no data
    return render_template(
        "dashboard_flask.html",
        predictions=[],
        richness=0,
        shannon=0,
        daily_counts="<p>No data</p>",
        alerts=[],
        geojson=[]
    )

if __name__ == "__main__":
    app.run(debug=True)
