"""Create figures, dataset sample and explanations from the first test run."""
import pickle, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from explain import explain
from diagnosis import LABELS
d, P = pickle.load(open("test0.pkl", "rb")); res = json.load(open("results.json"))
sim, F, E, Fs, As, st, conf = d["sim"], d["F"], d["E"], d["Fs"], d["As"], d["st"], d["conf"]
lab = sim["labels"]; T = sim["T"]; on = sim["onset"]; tt = np.arange(T) * 0.1
COL = {"Normal": "#4c78a8", "Fault": "#f58518", "Attack": "#d62728"}
# ---- Figure: simulated reported trajectories
fig, ax = plt.subplots(figsize=(6, 4.6))
for i, (s, c) in enumerate(lab): ax.plot(sim["rx"][i, :, 0], sim["rx"][i, :, 1], color=COL[c], lw=0.8, alpha=0.8)
for c in COL: ax.plot([], [], color=COL[c], label=c + " (true class)")
ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(fontsize=8, loc="best"); ax.set_title("Reported positions of 30 vehicles, 40 s run", fontsize=10)
plt.tight_layout(); plt.savefig("fig_traj.png", dpi=150); plt.close()
# ---- Figure: dashboard
def pick(name): return next(i for i, (s, _) in enumerate(lab) if s == name)
fig = plt.figure(figsize=(7, 8.6)); gs = fig.add_gridspec(4, 2, hspace=0.55, wspace=0.28)
for k, (name, title) in enumerate([("normal", "(a) Normal vehicle"), ("drift", "(b) Sensor drift (fault)"), ("spoof_jump", "(c) Position spoofing (attack)"), ("abnormal_mobility", "(d) Hard braking / sharp turn (normal)")]):
    ax = fig.add_subplot(gs[k // 2, k % 2]); i = pick(name)
    ax.plot(tt, Fs[i], color=COL["Fault"], label="Fault_score"); ax.plot(tt, As[i], color=COL["Attack"], label="Attack_score")
    ax.axhline(P["tf"], color="gray", ls=":", lw=0.8); ax.axvline(on * 0.1, color="k", ls="--", lw=0.8)
    ax2 = ax.twinx(); ax2.step(tt, st[i], color="#555", lw=0.8, where="post"); ax2.set_yticks([0, 1, 2, 3]); ax2.set_yticklabels(["N", "F", "A", "U"], fontsize=7); ax2.set_ylim(-0.2, 3.2)
    ax.set_title(title, fontsize=9); ax.set_xlabel("time (s)", fontsize=8); ax.tick_params(labelsize=7); ax.set_ylim(0, 0.7)
    if k == 0: ax.legend(fontsize=6, loc="upper left")
ax = fig.add_subplot(gs[2, :]); order = np.argsort([ (0 if c == "Normal" else 1 if c == "Fault" else 2, s) for s, c in lab] if False else [ ({"Normal":0,"Fault":1,"Attack":2}[c], s) [0]*10 + ["normal","abnormal_mobility","drift","stuck","noise","spoof_jump","spoof_ramp","replay"].index(s) for s, c in lab])
from matplotlib.colors import ListedColormap
ax.imshow(st[order][:, 30:], aspect="auto", cmap=ListedColormap(["#4c78a8", "#f58518", "#d62728", "#999999"]), vmin=0, vmax=3, extent=[3, 40, len(lab), 0], interpolation="nearest")
ax.axvline(on * 0.1, color="w", ls="--", lw=1); ax.set_title("(e) Diagnosis state of every vehicle (blue Normal, orange Fault, red Attack)", fontsize=8.5)
ax.set_xlabel("time (s)", fontsize=8); ax.set_ylabel("vehicle (sorted by scenario)", fontsize=8); ax.tick_params(labelsize=7)
ax = fig.add_subplot(gs[3, 0]); cm = np.array(res["cm"])[:3, :4]; ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
for a in range(3):
    for b in range(4): ax.text(b, a, f"{100 * cm[a, b] / cm[a].sum():.1f}", ha="center", va="center", fontsize=6.5, color="white" if cm[a, b] / cm[a].sum() > 0.5 else "black")
ax.set_xticks(range(4)); ax.set_xticklabels(["Normal", "Fault", "Attack", "Uncert."], fontsize=6.5); ax.set_yticks(range(3)); ax.set_yticklabels(["Normal", "Fault", "Attack"], fontsize=7)
ax.set_title("(f) Confusion matrix (row %)", fontsize=8.5); ax.set_xlabel("predicted", fontsize=8); ax.set_ylabel("actual", fontsize=8)
ax = fig.add_subplot(gs[3, 1]); x = np.arange(2); ax.bar(x - 0.18, [res["acc_base"] * 100, res["fpr_base"] * 100], 0.36, label="Baseline", color="#999999"); ax.bar(x + 0.18, [res["acc_prop"] * 100, res["fpr_prop"] * 100], 0.36, label="Proposed", color="#4c78a8")
ax.set_xticks(x); ax.set_xticklabels(["Accuracy (%)", "False-positive rate (%)"], fontsize=7); ax.legend(fontsize=7); ax.tick_params(labelsize=7); ax.set_title("(g) Baseline versus proposed", fontsize=8.5)
fig.suptitle("Security dashboard panels produced by the prototype", fontsize=10, y=0.93); plt.savefig("fig_dash.png", dpi=150, bbox_inches="tight"); plt.close()
# ---- dataset / feature sample
rows = []
for name, t in [("normal", 250), ("drift", 300), ("stuck", 300), ("spoof_jump", 200), ("replay", 200), ("abnormal_mobility", 170)]:
    i = pick(name)
    rows.append(dict(vehicle=i, scenario=name, t_s=round(t * 0.1, 1), x_m=round(sim["rx"][i, t, 0], 1), y_m=round(sim["rx"][i, t, 1], 1), speed=round(sim["rv"][i, t], 2),
                     msg_age_s=round(F["stale"][i, t], 1), vel_mismatch=round(F["m"][i, t], 2), noise_m=round(F["sigma"][i, t], 2), jump_m=round(F["jmax"][i, t], 1),
                     peer_err_m=round(F["peer_err"][i, t], 1), Fault_score=round(Fs[i, t], 2), Attack_score=round(As[i, t], 2), diagnosis=LABELS[st[i, t]]))
pd.DataFrame(rows).to_json("sample_rows.json", orient="records")
# full CSV of the first test run
recs = []
for i, (s, c) in enumerate(lab):
    for t in range(T):
        recs.append(dict(vehicle=i, scenario=s, true_class=c, t=round(t * 0.1, 1), ts=round(sim["ts"][i, t], 1), x=round(sim["rx"][i, t, 0], 2), y=round(sim["rx"][i, t, 1], 2), speed=round(sim["rv"][i, t], 3), heading=round(sim["rh"][i, t], 3),
                         **{k: round(float(F[k][i, t]), 3) for k in ["m", "sigma", "jmax", "stale", "peer_err"]}, fault_score=round(float(Fs[i, t]), 3), attack_score=round(float(As[i, t]), 3), diagnosis=LABELS[st[i, t]]))
pd.DataFrame(recs).to_csv("dataset_seed100.csv", index=False)
# explanations (real, from the run)
ex = {}
for name, key, t, code in [("spoof_jump", "attack", 300, 2), ("drift", "fault", 300, 1), ("replay", "replay", 300, 2), ("stuck", "stuck", 300, 1)]:
    i = pick(name); ex[key] = explain(F, E, i, t, st[i, t] if st[i, t] in (1, 2) else code, conf[i, t]) if st[i, t] in (1, 2) else "not diagnosed"
json.dump(ex, open("explanations.json", "w"), indent=1); print(json.dumps(ex, indent=1))
print(pd.DataFrame(rows).to_string())
