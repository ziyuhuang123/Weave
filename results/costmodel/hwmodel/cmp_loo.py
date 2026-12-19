import json, sys
old = json.load(open('results/costmodel/hwmodel/loo_report.json', encoding='utf-8'))
new = json.load(open('results/costmodel/hwmodel/loo_new_all.json', encoding='utf-8'))

def g(d, *ks):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d

print("platform | metric | OLD | NEW | delta")
for p in old:
    o, n = old[p], new.get(p, {})
    for sec in ('calib_summary', 'holdout_summary'):
        os_, ns_ = o.get(sec, {}), n.get(sec, {})
        if not os_ and not ns_:
            continue
        for m in ('mean_regret', 'max_regret', 'geomean_over_cd'):
            ov, nv = os_.get(m), ns_.get(m)
            if ov is None and nv is None:
                continue
            d = (nv - ov) if (ov is not None and nv is not None) else None
            flag = ''
            if m in ('mean_regret', 'max_regret') and d is not None and d > 1e-4:
                flag = '  <-- WORSE'
            if m == 'geomean_over_cd' and d is not None and d > 1e-4:
                flag = '  <-- slower vs cd'
            print(f"{p:10s} {sec[:5]:5s} {m:18s} {ov} {nv} {d}{flag}")
    # per-fold guard + holdout mean
    of = {f['held_out']: f for f in o.get('folds', [])}
    nf = {f['held_out']: f for f in n.get('folds', [])}
    for h in of:
        og = of[h].get('guard_margin'); ng = nf.get(h, {}).get('guard_margin')
        oh = g(of[h], 'holdout_summary', 'mean_regret'); nh = g(nf.get(h, {}), 'holdout_summary', 'mean_regret')
        if oh is not None and nh is not None and abs(nh - oh) > 1e-4:
            ogs = f"{og:.4f}" if og is not None else "NA"
            ngs = f"{ng:.4f}" if ng is not None else "NA"
            print(f"   fold {h:16s} guard {ogs}->{ngs} hold_mean {oh:.4f}->{nh:.4f}")
