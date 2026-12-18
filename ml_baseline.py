"""Optional ML baseline: random forest on the same per-message features (no rules, no explanations)."""
import json, numpy as np
from sklearn.ensemble import RandomForestClassifier
from run_experiments import prep, VAL_SEEDS, TEST_SEEDS, WARM
KEYS = ["m", "sigma", "jmax", "stale", "peer_err", "hmis", "acc", "stuck", "n_nb", "rv"]
def table(d):
    X = np.stack([np.abs(d["F"][k]) for k in KEYS], -1)[:, WARM:].reshape(-1, len(KEYS)); y = d["sim"]["truth"][:, WARM:].reshape(-1); return X, y
if __name__ == "__main__":
    tr = [table(prep(s)) for s in VAL_SEEDS]; te = [table(prep(s)) for s in TEST_SEEDS]
    Xtr = np.vstack([a for a, _ in tr]); ytr = np.concatenate([b for _, b in tr]); Xte = np.vstack([a for a, _ in te]); yte = np.concatenate([b for _, b in te])
    rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=0, n_jobs=-1).fit(Xtr, ytr); p = rf.predict(Xte)
    out = dict(accuracy=float((p == yte).mean()), false_positive_rate=float(((p > 0) & (yte == 0)).sum() / (yte == 0).sum()),
               feature_importance=dict(zip(KEYS, map(float, rf.feature_importances_))))
    json.dump(out, open("ml_results.json", "w"), indent=1); print(json.dumps(out, indent=1))
