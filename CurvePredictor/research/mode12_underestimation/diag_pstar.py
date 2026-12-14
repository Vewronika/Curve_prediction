"""Why is p* too low? Compare pieces of Mode 1 on a subsample of dates (12 industries)."""
import math, sys
import numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, r"C:/Diploma/CurvePredictor")
from method import algorithm_fast as af
from data_acess.provider import validate_dataframe

prices = validate_dataframe(pd.read_csv(r"C:/Diploma/CurvePredictor/data/french_12_industries_daily_vw.csv")).to_numpy(float)
Kp, K, H = 30, 30, 30
rows = []
for cutoff in range(Kp + K + 100, len(prices) - H - 1, 60):
    prior = prices[cutoff-K-Kp:cutoff-K+1].T; active = prices[cutoff-K:cutoff+1].T; future = prices[cutoff+1:cutoff+H+1].T
    N = prior.shape[0]; dt = 1/K
    mu = af._prior_drift(prior, Kp); omega = af._centred_paths(active, mu, K)
    dom = np.diff(omega, axis=1)
    eps = dom - dom.mean(axis=0, keepdims=True)
    sig_idio = math.sqrt(np.sum(eps**2)/(N*K*dt))   # Mode 1's sigma_0 (whole window)
    sig_total = math.sqrt(np.sum(dom**2)/(N*K*dt))
    fut = np.log(future / active[:, -1:])
    for B in (-0.05, -0.10, -0.15):
        H_real = af._realised_energy(omega, B, af.ALPHA, af.GAMMA, dt)
        r = dict(cutoff=cutoff, B=B, sig_idio=sig_idio, sig_total=sig_total)
        r["real_prior"] = np.mean((fut - np.arange(1, H+1)*mu[:, None]).min(axis=1) <= B)
        r["real_zero"] = np.mean(fut.min(axis=1) <= B)
        for name, sig in (("idio", sig_idio), ("total", sig_total)):
            omt = af._synthetic_paths(K, sig*math.sqrt(dt))
            L, d, W = af._synthetic_loss_and_interaction(omt, B, af.ALPHA, af.GAMMA, dt)
            beta, w = af.find_beta_star(H_real, L, W)
            r[f"p_uniform_{name}"] = d.mean()
            r[f"p_star_{name}"] = float(w @ d)
            r[f"beta_{name}"] = beta
            # Brownian theory over the horizon: P(min <= B) = 2 Phi(B / (sigma sqrt(T))), T = 1 (whole window)
            r[f"p_theory_{name}"] = 2*norm.cdf(B/sig)
        # drift estimation noise adds variance (H*se(mu))^2 with se(mu)=sigma/sqrt(Kp) per step... sigma per step = sig_total*sqrt(dt)
        s_step = sig_total*math.sqrt(dt)
        r["p_theory_total_plus_drift_noise"] = 2*norm.cdf(B/math.sqrt(s_step**2*H + (H*s_step/math.sqrt(Kp))**2))
        r["H_real"] = H_real
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(r"C:/Users/Veranika/AppData/Local/Temp/claude/s/594856176898/scratchpad/research/diag_pstar.csv", index=False)
cols = ["real_prior","real_zero","p_uniform_idio","p_star_idio","p_theory_idio","p_uniform_total","p_star_total","p_theory_total","p_theory_total_plus_drift_noise"]
print(len(df)//3, "dates")
print(df.groupby("B")[cols].mean().round(3).T.to_string())
print("sigma ratio total/idio:", round((df.sig_total/df.sig_idio).median(),2))
print("share of dates p_star_idio < p_uniform_idio:", round((df.p_star_idio < df.p_uniform_idio - 1e-9).mean(),2))
