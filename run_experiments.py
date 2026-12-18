"""Run tuning on validation seeds and evaluation on test seeds; writes results.json, dataset sample and figures."""
import json, itertools, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from generator import simulate, SCENARIOS
from features import extract
from checks import evidence, FAULT_ITEMS, ATTACK_ITEMS
from scoring import scores, WF, WA
from diagnosis import decide, persist, LABELS
from explain import explain, top_items
VAL_SEEDS = range(0, 5); TEST_SEEDS = range(100, 110); WARM = 30
RELEVANT = {"drift": {"f_drift"}, "stuck": {"f_stuck"}, "noise": {"f_noise"}, "spoof_jump": {"a_jump", "a_peer", "a_rate"},
            "spoof_ramp": {"a_peer", "a_rate"}, "replay": {"a_stale", "a_peer", "a_jump"}}

def prep(seed):
    sim = simulate(seed); F = extract(sim); E = evidence(F); Fs, As = scores(E)
    return dict(sim=sim, F=F, E=E, Fs=Fs, As=As)

def predict(d, p):
    cand, conf = decide(d["Fs"], d["As"], p["tf"], p["ta"], p["d"]); st = persist(cand, p["K"]); return cand, conf, st

def acc(d, st):
    tr = d["sim"]["truth"][:, WARM:]; return (st[:, WARM:] == tr).mean(), ((st[:, WARM:] >= 1) & (st[:, WARM:] <= 2) & (tr == 0)).sum() / max((tr == 0).sum(), 1)

if __name__ == "__main__":
    val = [prep(s) for s in VAL_SEEDS]
    best = None
    for tf, ta, dd, K in itertools.product([0.15, 0.2, 0.25, 0.3], [0.15, 0.2, 0.25, 0.3], [0.05, 0.1, 0.15], [3, 5, 10]):
        p = dict(tf=tf, ta=ta, d=dd, K=K); r = [acc(d, predict(d, p)[2]) for d in val]
        a, f = np.mean([x[0] for x in r]), np.mean([x[1] for x in r]); key = (round(a - 0.5 * f, 5))
        if best is None or key > best[0]: best = (key, p, a, f)
    P = best[1]; print("chosen", P, "val acc %.3f fpr %.3f" % (best[2], best[3]))
    test = [prep(s) for s in TEST_SEEDS]
    names = ["Normal", "Fault", "Attack", "Uncertain"]
    cm = np.zeros((4, 4), int); cmb = np.zeros((4, 4), int)
    per = {}; det_p = []; det_b = []; cover = [0, 0]; tot = [0, 0, 0]
    fpr_n = [0, 0, 0, 0]; scen_stats = {}
    for d in test:
        sim = d["sim"]; cand, conf, st = predict(d, P); d["st"], d["conf"], d["cand"] = st, conf, cand
        anyv = np.maximum.reduce([d["E"][k] for k in FAULT_ITEMS + ATTACK_ITEMS]) >= 0.5
        base = np.where(anyv, 2, 0); d["base"] = base
        tr = sim["truth"]
        for i, (scen, cls) in enumerate(sim["labels"]):
            s = slice(WARM, sim["T"])
            for pr, M in ((st, cm), (base, cmb)):
                np.add.at(M, (tr[i, s], pr[i, s]), 1)
            ss = scen_stats.setdefault(scen, dict(n=0, ok=0, tot=0, final_ok=0, det=[], det_b=[]))
            ss["n"] += 1; ss["ok"] += (st[i, s] == tr[i, s]).sum(); ss["tot"] += tr[i, s].size
            code = tr[i, -1]; last = st[i, -100:]; ss["final_ok"] += (np.bincount(last, minlength=4).argmax() == code)
            if code > 0:
                ok = np.where(st[i, sim["onset"]:] == code)[0]; ss["det"].append(int(ok[0]) if len(ok) else None)
                okb = np.where(base[i, sim["onset"]:] == code)[0]; ss["det_b"].append(int(okb[0]) if len(okb) else None)
                m = (st[i] >= 1) & (st[i] <= 2) & (tr[i] > 0); m[:sim["onset"]] = False
                for t in np.where(m)[0]:
                    cover[1] += 1; its = {k for k, _ in top_items(d["E"], i, t, st[i, t])}
                    cover[0] += bool(its & RELEVANT[scen])
    n = cm.sum(); accp = np.trace(cm) / n; accb = np.trace(cmb) / n
    fprp = cm[0, 1:3].sum() / cm[0].sum(); fprb = cmb[0, 1:3].sum() / cmb[0].sum()
    dp = [x for ss in scen_stats.values() for x in ss["det"] if x is not None]; db = [x for ss in scen_stats.values() for x in ss["det_b"] if x is not None]
    nd = sum(len(ss["det"]) for ss in scen_stats.values()); ndb = nd
    res = dict(params=P, val_acc=best[2], val_fpr=best[3], n_test_seqs=sum(ss["n"] for ss in scen_stats.values()), n_msgs=int(n),
               acc_prop=accp, acc_base=accb, fpr_prop=fprp, fpr_base=fprb,
               det_prop_mean=float(np.mean(dp)), det_prop_median=float(np.median(dp)), det_prop_rate=len(dp) / nd,
               det_base_mean=float(np.mean(db)) if db else None, det_base_rate=len(db) / ndb, coverage=cover[0] / cover[1], cm=cm.tolist(), cm_base=cmb.tolist(),
               scen={k: dict(n=v["n"], acc=v["ok"] / v["tot"], final=v["final_ok"] / v["n"],
                             det=(float(np.mean([x for x in v["det"] if x is not None])) if any(x is not None for x in v["det"]) else None),
                             det_rate=(sum(x is not None for x in v["det"]) / v["n"] if v["det"] else None)) for k, v in scen_stats.items()})
    # unit test TC8
    c8, _ = decide(np.array([0.30]), np.array([0.27]), P["tf"], P["ta"], P["d"]); res["tc8"] = LABELS[int(c8[0])]
    json.dump(res, open("results.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("cm", "cm_base")}, indent=1))
    print(np.array(cm)); print(np.array(cmb))
    np.save("test0.npy", np.array([0]))
    import pickle; pickle.dump((test[0], P), open("test0.pkl", "wb"))
