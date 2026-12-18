"""Evidence-based explanation generator."""
import numpy as np
from checks import FAULT_ITEMS, ATTACK_ITEMS
from scoring import WF, WA
TXT = {
 "a_jump": lambda F: f"position jump of {F['jmax']:.0f} m beyond the expected movement within the last second (plausible: below 5 m)",
 "a_stale": lambda F: f"message is {F['stale']:.1f} s old (expected: below 0.5 s)",
 "a_peer": lambda F: f"neighbours' range measurements disagree with the claimed position by about {F['peer_err']:.0f} m (expected: below 5 m)",
 "a_phys": lambda F: f"heading differs from direction of travel by {F['hmis']:.2f} rad or acceleration is {F['acc']:.1f} m/s^2",
 "a_rate": lambda F: f"velocity derived from positions differs from reported velocity by {F['m']:.1f} m/s, faster than a sensor drift normally grows",
 "f_drift": lambda F: f"reported velocity differs from position-derived velocity by {F['m']:.1f} m/s, gradual and persistent (expected: below 0.4 m/s)",
 "f_stuck": lambda F: "reported speed has stayed exactly constant for 1 s (a working sensor varies by about 0.1 m/s)",
 "f_noise": lambda F: f"position noise of {F['sigma']:.1f} m (expected: about 0.5 m)"}
def top_items(E, i, t, label):
    items, W = (ATTACK_ITEMS, WA) if label == 2 else (FAULT_ITEMS, WF)
    contrib = sorted(((W[k] * E[k][i, t], k) for k in items), reverse=True)
    return [(k, c) for c, k in contrib if c >= 0.02][:3]
def explain(F, E, i, t, label, conf, vid=None):
    row = {k: v[i, t] for k, v in F.items()}
    items = top_items(E, i, t, label)
    name = "Likely Attack" if label == 2 else "Likely Fault"
    ev = "; ".join(f"({n + 1}) {TXT[k](row)}" for n, (k, _) in enumerate(items))
    return f"Vehicle {i if vid is None else vid} - {name} (confidence {conf:.2f}). Evidence: {ev}."
