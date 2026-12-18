# Explainable Fault-versus-Attack Diagnosis for V2X Vehicle Messages (BCA3383)

## Setup
    pip install -r requirements.txt

## Run (in this order)
    python run_experiments.py   # tunes on seeds 0-4, tests on seeds 100-109 -> results.json, test0.pkl
    python ml_baseline.py       # optional random-forest baseline -> ml_results.json
    python make_figures.py      # figures, sample rows, explanations, dataset_seed100.csv
    streamlit run app.py        # interactive security dashboard

## Files
generator.py   V2X data generator (normal, abnormal mobility, drift, stuck speed, noise, spoofing, replay)
features.py    sliding-window feature extraction
checks.py      physical, temporal and peer-agreement checks -> evidence in [0, 1]
scoring.py     Fault_score and Attack_score (weighted sums)
diagnosis.py   decision rule (Algorithm 3.2) and persistence K (Algorithm 3.1)
explain.py     evidence-based explanation text
app.py         Streamlit dashboard
