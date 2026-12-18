"""Physical, temporal and peer-agreement checks -> evidence values in [0, 1]."""
import numpy as np
c01 = lambda x: np.clip(x, 0, 1)
FAULT_ITEMS = ["f_drift", "f_stuck", "f_noise"]
ATTACK_ITEMS = ["a_jump", "a_stale", "a_peer", "a_phys", "a_rate"]

def evidence(F):
    a_jump = c01((F["jmax"] - 20) / 40)
    a_stale = c01((F["stale"] - 0.5) / 2)
    a_peer = c01((F["peer_err"] - 15) / 40)
    a_rate = c01((F["m"] - 2.0) / 2.0)
    a_phys = np.maximum.reduce([c01((F["hmis"] - 0.8) / 0.8), c01((np.abs(F["acc"]) - 10) / 5), ((F["rv"] > 40) | (F["rv"] < 0)).astype(float)])
    E = dict(a_jump=a_jump, a_stale=a_stale, a_peer=a_peer, a_phys=a_phys, a_rate=a_rate,
             f_drift=c01((F["m"] - 0.4) / 0.8) * (1 - a_rate) * (1 - a_jump),
             f_stuck=F["stuck"], f_noise=c01((F["sigma"] - 1.5) / 3) * (1 - a_jump))
    warm = np.arange(F["m"].shape[1]) < 30
    for k in E: E[k] = np.where(warm[None, :], 0.0, E[k])
    return E
