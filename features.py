"""Sliding-window feature extraction."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv
DT = 0.1; W = 10; WL = 30

def _roll(arr, w, fn):
    out = np.full(arr.shape, np.nan); out[:, w - 1:] = fn(swv(arr, w, axis=1)); return out

def extract(sim):
    rx, rv, rh, ts = sim["rx"], sim["rv"], sim["rh"], sim["ts"]; N, T = rv.shape
    F = {"rv": rv}
    F["stale"] = np.arange(T)[None, :] * DT - ts
    step = np.zeros((N, T)); step[:, 1:] = np.linalg.norm(np.diff(rx, axis=1), axis=-1)
    F["jmax"] = _roll(step - rv * DT, W, lambda w: w.max(-1))
    vel = rv[..., None] * np.stack([np.cos(rh), np.sin(rh)], -1)
    mrep = swv(vel, WL, axis=1).mean(-1)[:, 1:]
    dvel = (rx[:, WL:] - rx[:, :T - WL]) / (WL * DT)
    m = np.full((N, T), np.nan); m[:, WL:] = np.linalg.norm(dvel - mrep, axis=-1); F["m"] = m
    A = np.stack([np.ones(W), np.arange(W)], 1); R = np.eye(W) - A @ np.linalg.inv(A.T @ A) @ A.T
    win = swv(rx, W, axis=1)
    res = np.einsum("ntcw,vw->ntcv", win, R)
    sg = np.full((N, T), np.nan); sg[:, W - 1:] = np.sqrt((res ** 2).sum((-1, -2)) / (2 * (W - 2))); F["sigma"] = sg
    F["stuck"] = np.nan_to_num(_roll(rv, W, lambda w: (w.std(-1) < 1e-3).astype(float)))
    d = rx[:, W - 1:] - rx[:, :T - W + 1]
    ang = np.arctan2(d[..., 1], d[..., 0])
    hm = swv(rh, W, axis=1); mh = np.arctan2(np.sin(hm).mean(-1), np.cos(hm).mean(-1))
    diff = np.abs(np.arctan2(np.sin(ang - mh), np.cos(ang - mh)))
    diff[np.linalg.norm(d, axis=-1) < 3] = 0
    hmis = np.full((N, T), np.nan); hmis[:, W - 1:] = diff; F["hmis"] = hmis
    acc = np.full((N, T), np.nan); acc[:, 5:] = (rv[:, 5:] - rv[:, :-5]) / 0.5; F["acc"] = acc
    # peer agreement: neighbours compare their measured range to the sender with the range implied by the claimed position
    P = sim["pos"].transpose(1, 0, 2); RX = rx.transpose(1, 0, 2)
    C = np.linalg.norm(RX[:, :, None, :] - P[:, None, :, :], axis=-1)
    err = np.abs(sim["Rm"] - C)
    mask = (sim["D"] <= sim["comm"]) & ~np.eye(N, dtype=bool)[None]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); e = np.nanmedian(np.where(mask, err, np.nan), axis=2)
    e = np.where(mask.sum(2) >= 3, e, 0.0).T
    F["n_nb"] = mask.sum(2).T
    F["peer_err"] = _roll(e, 5, lambda w: w.mean(-1))
    for k in F: F[k] = np.nan_to_num(F[k])
    return F
