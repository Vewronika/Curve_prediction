import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
def per_setup(df, label, models):
    res = []
    for (B, k), g in df.groupby(["B","k"]):
        y = g[label].to_numpy()
        if y.min() == y.max(): continue
        clim = y.mean()
        r = dict(B=B, k=k, n=len(g), rate=clim, brier_clim=np.mean((clim-y)**2))
        for m in models:
            f = g[m].to_numpy(); r[f"{m}|mean"] = f.mean(); r[f"{m}|brier"] = np.mean((f-y)**2); r[f"{m}|auc"] = roc_auc_score(y, f)
        res.append(r)
    return pd.DataFrame(res)
def summary(df, label, models, title):
    s = per_setup(df, label, models)
    out = pd.DataFrame({m: {"mean_forecast": s[f"{m}|mean"].mean(), "brier": s[f"{m}|brier"].mean(),
                            "skill_vs_clim": 1 - s[f"{m}|brier"].sum()/s.brier_clim.sum(), "auc_within_setup": s[f"{m}|auc"].mean()} for m in models}).T
    print(f"\n--- {title}: label {label}, crash rate {s.rate.mean():.3f}, {len(s)} setups ---"); print(out.round(3).to_string())
if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1], parse_dates=["date"]); models = sys.argv[2].split(",")
    for label in ("crash_prior","crash_zero"):
        summary(df, label, models, "all years")
        if len(sys.argv) > 3:
            cut = pd.Timestamp(sys.argv[3])
            summary(df[df.date < cut], label, models, f"before {cut.year}")
            summary(df[df.date >= cut], label, models, f"from {cut.year}")
