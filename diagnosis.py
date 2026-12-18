"""Threshold-and-margin decision rule (Algorithm 3.2) and persistence (Algorithm 3.1)."""
import numpy as np
LABELS = ["Normal", "Likely Fault", "Likely Attack", "Uncertain"]
def decide(Fs, As, tf, ta, d):
    cand = np.full(Fs.shape, 3); conf = np.zeros(Fs.shape)
    normal = (Fs < tf) & (As < ta); att = (As >= ta) & (As - Fs > d); flt = (Fs >= tf) & (Fs - As > d)
    cand[normal] = 0; cand[flt] = 1; cand[att] = 2
    conf[att] = np.minimum(1, 0.5 + (As - Fs)[att] / 2); conf[flt] = np.minimum(1, 0.5 + (Fs - As)[flt] / 2)
    conf[normal] = 1 - np.maximum(Fs, As)[normal]
    return cand, conf
def persist(cand, K):
    N, T = cand.shape; state = np.zeros((N, T), int)
    for t in range(T):
        if t >= K - 1 and t > 0:
            same = (cand[:, t - K + 1:t + 1] == cand[:, t:t + 1]).all(1)
            state[:, t] = np.where(same, cand[:, t], state[:, t - 1])
        elif t > 0: state[:, t] = state[:, t - 1]
    return state
