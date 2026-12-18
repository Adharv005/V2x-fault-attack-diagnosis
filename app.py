"""Streamlit dashboard:  streamlit run app.py"""
import numpy as np, pandas as pd, streamlit as st
from generator import simulate
from features import extract
from checks import evidence
from scoring import scores
from diagnosis import decide, persist, LABELS
from explain import explain
st.set_page_config(page_title="V2X Fault vs Attack", layout="wide")
st.title("Explainable Fault-versus-Attack Diagnosis for V2X Messages")
seed = st.sidebar.number_input("Simulation seed", 0, 10000, 100)
tf = st.sidebar.slider("Fault threshold (tau_f)", 0.05, 0.5, 0.15, 0.01); ta = st.sidebar.slider("Attack threshold (tau_a)", 0.05, 0.5, 0.15, 0.01)
dl = st.sidebar.slider("Margin (delta)", 0.0, 0.3, 0.05, 0.01); K = st.sidebar.slider("Persistence K", 1, 15, 3)
@st.cache_data
def run(seed):
    sim = simulate(int(seed)); F = extract(sim); E = evidence(F); Fs, As = scores(E); return sim, F, E, Fs, As
sim, F, E, Fs, As = run(seed)
cand, conf = decide(Fs, As, tf, ta, dl); state = persist(cand, K)
ids = [f"Vehicle {i} - {s} ({c})" for i, (s, c) in enumerate(sim["labels"])]
sel = st.selectbox("Vehicle", range(len(ids)), format_func=lambda i: ids[i])
t = st.slider("Time (s)", 3.0, 39.9, 30.0, 0.1); ti = int(t * 10); tt = np.arange(sim["T"]) / 10
c1, c2 = st.columns(2)
c1.subheader("Scores over time"); c1.line_chart(pd.DataFrame({"Fault_score": Fs[sel], "Attack_score": As[sel]}, index=tt))
c2.subheader("Diagnosis state (0 Normal, 1 Fault, 2 Attack, 3 Uncertain)"); c2.line_chart(pd.DataFrame({"state": state[sel]}, index=tt))
lab = state[sel, ti]; st.subheader(f"At {t:.1f} s: {LABELS[lab]}")
st.write(explain(F, E, sel, ti, lab, conf[sel, ti]) if lab in (1, 2) else "No fault or attack diagnosed for this vehicle at this time.")
st.subheader("All vehicles at this time")
st.dataframe(pd.DataFrame({"vehicle": range(sim["N"]), "true scenario": [s for s, _ in sim["labels"]], "true class": [c for _, c in sim["labels"]],
    "diagnosis": [LABELS[x] for x in state[:, ti]], "Fault_score": Fs[:, ti].round(2), "Attack_score": As[:, ti].round(2)}), use_container_width=True)
