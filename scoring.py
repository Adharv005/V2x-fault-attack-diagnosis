"""Fault / attack evidence scoring: weighted sums."""
import numpy as np
from checks import FAULT_ITEMS, ATTACK_ITEMS
WF = dict(f_drift=0.4, f_stuck=0.3, f_noise=0.3)
WA = dict(a_jump=0.25, a_stale=0.20, a_peer=0.30, a_phys=0.05, a_rate=0.20)
def scores(E):
    return sum(WF[k] * E[k] for k in FAULT_ITEMS), sum(WA[k] * E[k] for k in ATTACK_ITEMS)
