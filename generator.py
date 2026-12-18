"""V2X data generator: simulates vehicles and labelled fault / attack / normal scenarios."""
import numpy as np
DT = 0.1  # 10 Hz broadcast
SCENARIOS = [("normal", "Normal", 10), ("abnormal_mobility", "Normal", 4), ("drift", "Fault", 3), ("stuck", "Fault", 3),
             ("noise", "Fault", 3), ("spoof_jump", "Attack", 3), ("spoof_ramp", "Attack", 2), ("replay", "Attack", 2)]
CLASS_CODE = {"Normal": 0, "Fault": 1, "Attack": 2}

def simulate(seed, T=400, onset=150, comm=300.0):
    rng = np.random.default_rng(seed)
    labels = [(s, c) for s, c, n in SCENARIOS for _ in range(n)]
    labels = [labels[i] for i in rng.permutation(len(labels))]
    N = len(labels)
    pos = np.zeros((N, T, 2)); v = np.zeros((N, T)); h = np.zeros((N, T))
    for i, (scen, _) in enumerate(labels):
        p = rng.uniform(0, 800, 2); vi = rng.uniform(15, 22); hi = rng.normal(0, 0.3)
        a_s = w_s = 0.0
        kind = rng.integers(0, 2)  # abnormal mobility: 0 = hard braking, 1 = sharp turn
        for t in range(T):
            pos[i, t] = p; v[i, t] = vi; h[i, t] = hi
            a_s = 0.95 * a_s + rng.normal(0, 0.08)
            w_s = 0.95 * w_s + rng.normal(0, 0.004) - 0.002 * hi
            a, w = a_s, w_s
            if scen == "abnormal_mobility" and onset + 10 <= t < onset + 30:
                if kind == 0: a = -8.0
                else: w = 0.8
            vi = float(np.clip(vi + a * DT, 3, 30)); hi += w * DT
            p = p + vi * DT * np.array([np.cos(hi), np.sin(hi)])
    rx = pos + rng.normal(0, 0.5, (N, T, 2)); rv = v + rng.normal(0, 0.1, (N, T)); rh = h + rng.normal(0, 0.02, (N, T))
    ts = np.tile(np.arange(T) * DT, (N, 1))
    rx0, rv0, rh0, ts0 = rx.copy(), rv.copy(), rh.copy(), ts.copy()
    k = np.arange(T - onset)
    for i, (scen, _) in enumerate(labels):
        ang = rng.uniform(0, 2 * np.pi); d = np.array([np.cos(ang), np.sin(ang)])
        if scen == "drift": rx[i, onset:] += (rng.uniform(0.8, 1.5) * DT * k)[:, None] * d
        elif scen == "stuck": rv[i, onset:] = rv[i, onset]
        elif scen == "noise": rx[i, onset:] = pos[i, onset:] + rng.normal(0, 6, (T - onset, 2))
        elif scen == "spoof_jump": rx[i, onset:] += rng.uniform(60, 200) * d
        elif scen == "spoof_ramp": rx[i, onset:] += np.minimum(4 * DT * k, 200)[:, None] * d
        elif scen == "replay":
            dl = int(rng.integers(30, 100)); s = slice(onset - dl, T - dl)
            rx[i, onset:], rv[i, onset:], rh[i, onset:], ts[i, onset:] = rx0[i, s], rv0[i, s], rh0[i, s], ts0[i, s]
    P = pos.transpose(1, 0, 2)  # (T,N,2)
    D = np.linalg.norm(P[:, :, None, :] - P[:, None, :, :], axis=-1)
    Rm = D + rng.normal(0, 1.0, D.shape)  # neighbours' ranging measurements to the sender
    truth = np.zeros((N, T), int)
    for i, (scen, cls) in enumerate(labels): truth[i, onset:] = CLASS_CODE[cls]
    return dict(labels=labels, pos=pos, rx=rx, rv=rv, rh=rh, ts=ts, D=D, Rm=Rm, truth=truth, onset=onset, T=T, N=N, comm=comm)
