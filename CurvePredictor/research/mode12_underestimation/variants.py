"""Full crash probabilities for algorithm variants on a subsample of dates, and scores."""
import math, sys
import numpy as np, pandas as pd
from scipy.stats import norm, binom
from sklearn.metrics import roc_auc_score
sys.path.insert(0, r"C:/Diploma/CurvePredictor")
from method import algorithm_fast as af
from method.algorithm_plus import factor_tail_probability
from data_acess.provider import validate_dataframe

GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40)   # integrate over a standard normal factor
GH_W = GH_W / GH_W.sum()
DRIFT_Z = np.random.default_rng(7).standard_normal(af.N_PATHS)

def factor_tail(p, rho, N, k):
    """One-factor Gaussian (Vasicek) P(count >= k), the same function Mode 1+ uses."""
    return factor_tail_probability(k, N, p, rho)

def run(path, Kp, K, H, step, ks_frac=(0.2,0.33,0.5), Bs=(-0.05,-0.10,-0.15)):
    prices = validate_dataframe(pd.read_csv(path)).to_numpy(float)
    dates = validate_dataframe(pd.read_csv(path)).index
    rows = []
    N = prices.shape[1]
    ks = sorted({min(N, max(3, math.ceil(f*N))) for f in ks_frac})
    for cutoff in range(Kp + K, len(prices) - H - 1, step):
        prior = prices[cutoff-K-Kp:cutoff-K+1].T; active = prices[cutoff-K:cutoff+1].T; future = prices[cutoff+1:cutoff+H+1].T
        dt = 1/K
        mu = af._prior_drift(prior, Kp); omega = af._centred_paths(active, mu, K)
        dom = np.diff(omega, axis=1); eps = dom - dom.mean(axis=0, keepdims=True)
        sig_idio = math.sqrt(np.sum(eps**2)/(N*K*dt)); sig_total = math.sqrt(np.sum(dom**2)/(N*K*dt))
        r = np.diff(np.log(active), axis=1); c = np.corrcoef(r); rho = float(np.mean(c[np.triu_indices(N,1)]))
        fut = np.log(future / active[:, -1:])
        for B in Bs:
            H_real = af._realised_energy(omega, B, af.ALPHA, af.GAMMA, dt)
            cnt_prior = int(np.sum((fut - np.arange(1, H+1)*mu[:, None]).min(axis=1) <= B))
            cnt_zero = int(np.sum(fut.min(axis=1) <= B))
            p = {}
            for name, sig in (("idio", sig_idio), ("total", sig_total), ("drift", sig_total)):
                omt = af._synthetic_paths(K, sig*math.sqrt(dt))
                if name == "drift":
                    # the event subtracts a trend estimated from K_prior steps; its error grows with time
                    omt = omt + np.arange(K+1)[None, :] * (sig*math.sqrt(dt)/math.sqrt(Kp)) * DRIFT_Z[:, None]
                L, d, W = af._synthetic_loss_and_interaction(omt, B, af.ALPHA, af.GAMMA, dt)
                beta, w = af.find_beta_star(H_real, L, W)
                p[f"gibbs_{name}"] = float(w @ d); p[f"uniform_{name}"] = float(d.mean())
            for k in ks:
                row = dict(date=dates[cutoff], B=B, k=k, N=N, rho=rho, crash_prior=int(cnt_prior>=k), crash_zero=int(cnt_zero>=k))
                row["current"] = af.binomial_tail_probability(k, N, p["gibbs_idio"])   # = Mode 1 today
                row["total_binom"] = af.binomial_tail_probability(k, N, p["gibbs_total"])
                row["total_factor"] = factor_tail(p["gibbs_total"], rho, N, k)
                row["uniform_total_factor"] = factor_tail(p["uniform_total"], rho, N, k)
                row["drift_factor"] = factor_tail(p["gibbs_drift"], rho, N, k)
                row["uniform_drift_factor"] = factor_tail(p["uniform_drift"], rho, N, k)
                row["idio_factor"] = factor_tail(p["gibbs_idio"], rho, N, k)
                rows.append(row)
    return pd.DataFrame(rows)

def score(df, label, models):
    out = []
    for m in models:
        y = df[label].to_numpy(); f = df[m].to_numpy()
        out.append(dict(model=m, mean_forecast=f.mean(), brier=np.mean((f-y)**2), auc=roc_auc_score(y, f)))
    base = df[label].mean()
    out.append(dict(model="climatology(in-sample)", mean_forecast=base, brier=np.mean((base-df[label])**2), auc=0.5))
    s = pd.DataFrame(out).set_index("model"); s.insert(0, "crash_rate", base)
    s["brier_skill_vs_clim"] = 1 - s.brier / s.loc["climatology(in-sample)","brier"]
    return s

if __name__ == "__main__":
    path, name, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
    df = run(path, 30, 30, 30, step)
    df.to_csv(sys.argv[4] if len(sys.argv) > 4 else f"variants_{name}.csv", index=False)
    models = ["current","idio_factor","total_binom","total_factor","uniform_total_factor","drift_factor","uniform_drift_factor"]
    for label in ("crash_prior","crash_zero"):
        print(f"\n=== {name}, label {label}, {df.date.nunique()} dates, {len(df)} rows ===")
        pass
