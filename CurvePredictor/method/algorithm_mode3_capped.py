import math
import random


def run_algorithm(P_prior, P, N, K_prior, K, k_target, B):
    """Run the model with B as a decimal-scale log-return barrier."""
    T = 1.0
    dt = T / K
    alpha = 1.0
    gamma = 0.5

    # 1.1 Estimate per-step drift mu_hat[i] from the prior window
    # Formula: mu_hat_i = (1 / K_prior) * log( P_prior_i(K_prior) / P_prior_i(0) )
    mu_hat = [0.0 for i in range(N)]
    for i in range(N):
        initial_prior_price = P_prior[i][0]
        final_prior_price = P_prior[i][K_prior]
        total_prior_log_return = math.log(final_prior_price / initial_prior_price)
    mu_hat[i] = total_prior_log_return / K_prior if K_prior > 0 else 0.0

    # 1.2 Cumulative log-returns in active window: Y_i(t_m) = log(P_i(t_m) / P_i(0))
    Y = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        initial_price = P[i][0]
        for m in range(K + 1):
            Y[i][m] = math.log(P[i][m] / initial_price) if initial_price > 0 else 0.0

    # 1.3 Remove prior linear drift to construct centered trajectories omega_i(t_m)
    # Formula: omega_i(t_m) = Y_i(t_m) - m * mu_hat_i
    omega = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        for m in range(K + 1):
            omega[i][m] = Y[i][m] - (m * mu_hat[i])

    # 1.4 Time increments: d_omega_i(t_m) = omega_i(t_m) - omega_i(t_{m-1})
    d_omega = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        for m in range(1, K + 1):
            d_omega[i][m] = omega[i][m] - omega[i][m - 1]

    # 1.5 Idiosyncratic residuals: subtract cross-sectional average of increments at each step m
    epsilon = [[0.0 for m in range(K + 1)] for i in range(N)]
    for m in range(1, K + 1):
        sum_across_stocks = 0.0
        for j in range(N):
            sum_across_stocks += d_omega[j][m]
        market_average = sum_across_stocks / N

        for i in range(N):
            epsilon[i][m] = d_omega[i][m] - market_average

    # 1.6 Calibrate baseline volatility sigma_0 via MLE
    sum_squared_epsilon = 0.0
    for i in range(N):
        for m in range(1, K + 1):
            sum_squared_epsilon += epsilon[i][m] ** 2

    sigma_0 = math.sqrt(sum_squared_epsilon / (N * K * dt))

    # 1.7 Compute realized intensive energy H_real
    sum_individual_losses = 0.0
    for i in range(N):
        if min(omega[i]) <= B:
            sum_individual_losses += alpha
    avg_individual_loss = sum_individual_losses / N

    sum_pairwise_interactions = 0.0
    for i in range(N):
        for j in range(N):
            integral_ij = 0.0
            for m in range(1, K + 1):
                integral_ij += omega[i][m] * omega[j][m] * dt
            sum_pairwise_interactions += gamma * integral_ij
    avg_pairwise_interaction = sum_pairwise_interactions / (N ** 2)

    H_real = avg_individual_loss + 0.5 * avg_pairwise_interaction

    print(f"Estimated per-step drifts mu_hat: {[round(x, 5) for x in mu_hat]}") 
    print(f"Stage 1 -> sigma_0: {sigma_0:.6f}, H_real: {H_real:.6f}")  

    S = 200  # Number of synthetic Monte Carlo paths
    random.seed(42)  # Fixed seed for reproducibility

    # 2.1 Generate S scaled Brownian motion paths omega_tilde[s][m]
    omega_tilde = [[0.0 for m in range(K + 1)] for s in range(S)]
    step_std = sigma_0 * math.sqrt(dt)

    for s in range(S):
        omega_tilde[s][0] = 0.0
        for m in range(1, K + 1):
            z = random.gauss(0.0, 1.0)
            omega_tilde[s][m] = omega_tilde[s][m - 1] + step_std * z

    # 2.2 Compute synthetic individual loss vector L (length S) and default indicator d
    L = [0.0 for s in range(S)]
    d = [0.0 for s in range(S)]

    for s in range(S):
        if min(omega_tilde[s]) <= B:
            L[s] = alpha
            d[s] = 1.0
        else:
            L[s] = 0.0
            d[s] = 0.0

    # 2.3 Compute synthetic pairwise interaction matrix W (size S x S)
    W = [[0.0 for r in range(S)] for s in range(S)]

    for s in range(S):
        for r in range(s, S):
            integral_sr = 0.0
            for m in range(1, K + 1):
                integral_sr += omega_tilde[s][m] * omega_tilde[r][m] * dt
            value = gamma * integral_sr
            W[s][r] = value
            W[r][s] = value

    print(f"Stage 2 -> Generated {S} paths. Defaulted synthetic paths: {int(sum(d))}/{S}")  

    beta_star, w_star = find_beta_star(H_real, L, W)
    E_check, _ = solve_weights_and_energy(beta_star, L, W)

    print(f"Stage 3 -> Calibrated beta*: {beta_star:.6f}")  
    print(f"Stage 3 -> Energy check E(beta*): {E_check:.6f} vs H_real: {H_real:.6f}") 

    #k_target = 3  # at least 3
    result = predict_systemic_crash(k_target, N, w_star, d, L, W, beta_star)

    print("\n--- STAGE 4 FINAL RESULTS ---")  
    print(f"Single-stock equilibrium default prob (p*): {result['p_star']:.6f}") 
    print(f"Target crash fraction (q = k/N):            {result['q']:.6f}")  
    print(f"Rate function I*(q):                        {result['I_q']:.6f}")  
    print(f"Exponent N * I*(q):                         {result['exponent']:.6f}") 
    print(f"Underflow flag (>= 700):                    {result['underflow_flag']}")  
    print(f"Crash Probability P_N(Crash_{{k,N}}):         {result['crash_probability']:.6e}")  
    print(f"Log Crash Probability:                      {result['log_crash_probability']:.6f}")  

    return result


def solve_weights_and_energy(beta, L, W, tolerance=1e-8, max_iterations=500):
    """
    INNER LOOP: For a fixed candidate temperature beta, finds the
    self-consistent equilibrium weights w*(beta) and expected energy E(beta).
    """
    S = len(L)

    # Initialize uniform weights: w_s^{(0)} = 1 / S
    w = [1.0 / S for s in range(S)]

    for iteration in range(max_iterations):
        # Step 1: Compute interaction field h^{(n)} = W * w^{(n)}
        h = [0.0 for s in range(S)]
        for s in range(S):
            sum_interaction = 0.0
            for r in range(S):
                sum_interaction += W[s][r] * w[r]
            h[s] = sum_interaction

        # Step 2: Compute unnormalized weights w_tilde^{(n+1)}
        # Using max-shift inside exp() to prevent float64 underflow/overflow
        exponents = [0.0 for s in range(S)]
        for s in range(S):
            exponents[s] = -(L[s] + h[s]) / beta

        max_exponent = max(exponents)

        w_tilde = [0.0 for s in range(S)]
        for s in range(S):
            w_tilde[s] = math.exp(exponents[s] - max_exponent)

        # Step 3: Normalize to enforce sum(w_new) = 1
        sum_w_tilde = sum(w_tilde)
        w_new = [0.0 for s in range(S)]
        for s in range(S):
            w_new[s] = w_tilde[s] / sum_w_tilde

        # Apply 0.5 damping for stability and check max coordinate change
        max_diff = 0.0
        for s in range(S):
            damped_value = 0.5 * w[s] + 0.5 * w_new[s]
            diff = abs(damped_value - w[s])
            if diff > max_diff:
                max_diff = diff
            w[s] = damped_value

        if max_diff < tolerance:
            break

    # Compute final interaction field h* for the converged weights w
    h_star = [0.0 for s in range(S)]
    for s in range(S):
        sum_interaction = 0.0
        for r in range(S):
            sum_interaction += W[s][r] * w[r]
        h_star[s] = sum_interaction

    # Compute expected Hamiltonian energy: E(beta) = w^T L + 0.5 * w^T h*
    expected_L = 0.0
    expected_W = 0.0
    for s in range(S):
        expected_L += w[s] * L[s]
        expected_W += 0.5 * w[s] * h_star[s]

    E_beta = expected_L + expected_W
    return E_beta, w


def find_beta_star(H_real, L, W, tolerance=1e-6, max_bisection_steps=60):
    """
    Solve E(beta*) - H_real = 0 via bisection.

    The energy is bounded above by its value at uniform weights as beta tends
    to infinity. If H_real is outside the attainable energy range, fail
    explicitly instead of returning weights from an unbracketed bisection.
    """
    if not math.isfinite(H_real):
        raise ValueError("H_real must be finite for beta calibration.")
    if not L:
        raise ValueError("At least one synthetic path is required for beta calibration.")
    if len(W) != len(L) or any(len(row) != len(L) for row in W):
        raise ValueError("W must be a square interaction matrix matching L.")

    path_count = len(L)
    energy_at_infinite_beta = (
        sum(L) / path_count
        + 0.5 * sum(sum(row) for row in W) / (path_count ** 2)
    )
    energy_tolerance = tolerance * max(1.0, abs(H_real), abs(energy_at_infinite_beta))
    if H_real >= energy_at_infinite_beta - energy_tolerance:
        raise ValueError(
            "Beta calibration is infeasible: observed H_real="
            f"{H_real:.8g} is at or above the maximum achievable model energy "
            f"E(inf)={energy_at_infinite_beta:.8g}. No calibrated allocation was produced."
        )

    beta_low = 1e-8
    beta_high = 1.0

    E_low, _ = solve_weights_and_energy(beta_low, L, W)
    if E_low > H_real + energy_tolerance:
        raise ValueError(
            "Beta calibration is infeasible at the lower end: observed H_real="
            f"{H_real:.8g} is below E(beta_low)={E_low:.8g}."
        )

    E_high, _ = solve_weights_and_energy(beta_high, L, W)
    while E_high < H_real and beta_high < 1e5:
        beta_high *= 2.0
        E_high, _ = solve_weights_and_energy(beta_high, L, W)

    if E_high < H_real:
        raise ValueError(
            "Beta calibration could not bracket a solution: observed H_real="
            f"{H_real:.8g}, E(beta_high)={E_high:.8g}, "
            f"E(inf)={energy_at_infinite_beta:.8g}."
        )

    for step in range(max_bisection_steps):
        beta_mid = 0.5 * (beta_low + beta_high)
        E_mid, w_star = solve_weights_and_energy(beta_mid, L, W)

        error = E_mid - H_real
        if abs(error) < tolerance:
            return beta_mid, w_star

        if error < 0.0:
            # E(beta_mid) is too small
            beta_low = beta_mid
        else:
            # E(beta_mid) is too large
            beta_high = beta_mid

    raise RuntimeError(
        "Beta calibration did not converge within "
        f"{max_bisection_steps} bisection steps; final energy error={error:.8g}."
    )





def compute_free_energy(weights, L, W, beta_star):
    """
    Computes F(v) = KL(v || Uniform) + (1 / beta*) * (v^T L + 0.5 * v^T W v)
    """
    S = len(weights)

    # 1. Discrete KL divergence: sum_s v_s * log(S * v_s)
    kl_div = 0.0
    for s in range(S):
        if weights[s] > 0.0:
            kl_div += weights[s] * math.log(S * weights[s])

    # 2. Expected individual loss: sum_s v_s * L_s
    expected_L = 0.0
    for s in range(S):
        expected_L += weights[s] * L[s]

    # 3. Expected pairwise interaction: 0.5 * sum_s sum_r v_s * W_{s,r} * v_r
    expected_W = 0.0
    for s in range(S):
        interaction_s = 0.0
        for r in range(S):
            interaction_s += W[s][r] * weights[r]
        expected_W += 0.5 * weights[s] * interaction_s

    return kl_div + (expected_L + expected_W) / beta_star


def solve_tilted_weights(theta, d, L, W, beta_star):
    """
    INNER LOOP FOR v(theta):
    Shifts L_s -> L_s - beta* * theta * d_s and reuses the exact Stage 3 solver.
    """
    S = len(L)
    L_shifted = [0.0 for s in range(S)]
    for s in range(S):
        L_shifted[s] = L[s] - beta_star * theta * d[s]

    _, v_theta = solve_weights_and_energy(beta_star, L_shifted, W)
    return v_theta


def compute_default_prob(weights, d):
    """
    Computes total probability mass assigned to defaulted paths: sum_s weights_s * d_s
    """
    prob = 0.0
    for s in range(len(weights)):
        prob += weights[s] * d[s]
    return prob


def find_rate_function_I(q, p_star, w_star, d, L, W, beta_star, tolerance=1e-6, max_steps=60):
    """
    OUTER LOOP FOR theta*:
    Finds theta* such that sum_s v_s(theta*) * d_s = q, then computes I*(q).
    """
    # Case 1: Typical regime (q <= p*), no tilting needed
    if q <= p_star:
        return 0.0, w_star

    # Case 2: Rare crash regime (q > p*), find theta* via bisection
    theta_low = 0.0
    theta_high = 0.5

    # Same as before
    v_high = solve_tilted_weights(theta_high, d, L, W, beta_star)
    p_high = compute_default_prob(v_high, d)

    while p_high < q:
        theta_high *= 2.0
        v_high = solve_tilted_weights(theta_high, d, L, W, beta_star)
        p_high = compute_default_prob(v_high, d)
        if theta_high > 1e4:
            print("Warning: Target q is too close to 1.0 for the available synthetic paths.")
            break

    # Bisection loop
    theta_mid = 0.5 * (theta_low + theta_high)
    v_star = w_star

    for step in range(max_steps):
        theta_mid = 0.5 * (theta_low + theta_high)
        v_star = solve_tilted_weights(theta_mid, d, L, W, beta_star)
        p_mid = compute_default_prob(v_star, d)

        error = p_mid - q
        if abs(error) < tolerance:
            break

        if error < 0.0:
            # p(theta_mid) is too small
            theta_low = theta_mid
        else:
            # p(theta_mid) is too large
            theta_high = theta_mid

    # Evaluate I*(q) = F(v*) - F(w*)
    F_min = compute_free_energy(w_star, L, W, beta_star)
    F_tilted = compute_free_energy(v_star, L, W, beta_star)
    I_q = max(0.0, F_tilted - F_min)

    return I_q, v_star


def binomial_tail_probability(k, N, p_star):
    """
    Computes exact Binomial upper tail: sum_{j=k}^N C(N, j) * (p*)^j * (1 - p*)^{N - j}
    """
    total_prob = 0.0
    for j in range(k, N + 1):
        combinations = math.comb(N, j)
        term = combinations * (p_star ** j) * ((1.0 - p_star) ** (N - j))
        total_prob += term
    return total_prob


def predict_systemic_crash(k, N, w_star, d, L, W, beta_star):
    """
    output: Evaluates P_N(Crash_{k, N}) using the N * I*(q) < 700 decisioning.
    """
    q = k / N
    p_star = compute_default_prob(w_star, d)
    I_q, v_star = find_rate_function_I(q, p_star, w_star, d, L, W, beta_star)

    exponent = N * I_q

    if exponent < 700.0:
        underflow_flag = False
        crash_prob = binomial_tail_probability(k, N, p_star)
        log_crash_prob = math.log(crash_prob) if crash_prob > 0.0 else -exponent
    else:
        underflow_flag = True
        crash_prob = 0.0
        log_crash_prob = -exponent

    return {
        "k": k,
        "N": N,
        "q": q,
        "p_star": p_star,
        "I_q": I_q,
        "exponent": exponent,
        "underflow_flag": underflow_flag,
        "crash_probability": crash_prob,
        "log_crash_probability": log_crash_prob,
    }


def run_algorithm_mode2(P_prior, P, N, K_prior, K, k_target, B):
    T = 1.0
    dt = T / K
    alpha = 1.0
    gamma = 0.5

    # 1.1 Estimate per-step drift mu_hat[i] from the prior window
    # Formula: mu_hat_i = (1 / K_prior) * log( P_prior_i(K_prior) / P_prior_i(0) )
    mu_hat = [0.0 for i in range(N)]
    for i in range(N):
        initial_prior_price = P_prior[i][0]
        final_prior_price = P_prior[i][K_prior]
        total_prior_log_return = math.log(final_prior_price / initial_prior_price)
        mu_hat[i] = total_prior_log_return / K_prior if K_prior > 0 else 0.0

    # 1.2 Cumulative log-returns in active window: Y_i(t_m) = log(P_i(t_m) / P_i(0))
    Y = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        initial_price = P[i][0]
        for m in range(K + 1):
            Y[i][m] = math.log(P[i][m] / initial_price) if initial_price > 0 else 0.0

    # 1.3 Remove prior linear drift to construct centered trajectories omega_i(t_m)
    # Formula: omega_i(t_m) = Y_i(t_m) - m * mu_hat_i
    omega = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        for m in range(K + 1):
            omega[i][m] = Y[i][m] - (m * mu_hat[i])

    # 1.4 Time increments: d_omega_i(t_m) = omega_i(t_m) - omega_i(t_{m-1})
    d_omega = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        for m in range(1, K + 1):
            d_omega[i][m] = omega[i][m] - omega[i][m - 1]

    # 1.5 Idiosyncratic residuals: subtract cross-sectional average of increments at each step m
    epsilon = [[0.0 for m in range(K + 1)] for i in range(N)]
    for m in range(1, K + 1):
        sum_across_stocks = 0.0
        for j in range(N):
            sum_across_stocks += d_omega[j][m]
        market_average = sum_across_stocks / N

        for i in range(N):
            epsilon[i][m] = d_omega[i][m] - market_average

    # 1.6 Calibrate individual baseline volatilities sigma_hat[i] via MLE & standardize paths
    sigma_hat = [0.0 for i in range(N)]
    for i in range(N):
        sum_squared_epsilon_i = 0.0
        for m in range(1, K + 1):
            sum_squared_epsilon_i += epsilon[i][m] ** 2
        sigma_hat[i] = max(math.sqrt(sum_squared_epsilon_i / (K * dt)), 1e-8)

    sigma_avg = sum(sigma_hat) / N
    B_tilde = B / sigma_avg

    for i in range(N):
        for m in range(K + 1):
            omega[i][m] = omega[i][m] / sigma_hat[i]

    # 1.6b Compute prior regime statistics (D_prior, rho_prior_plus) for Mode 2 functionals
    alpha_eff = alpha
    gamma_eff = gamma
    if K_prior > 0:
        xi_prior = [[0.0 for k in range(K_prior + 1)] for i in range(N)]
        for i in range(N):
            init_p = P_prior[i][0]
            for k in range(K_prior + 1):
                y_p = math.log(P_prior[i][k] / init_p) if init_p > 0 else 0.0
                xi_prior[i][k] = (y_p - k * mu_hat[i]) / sigma_hat[i]

        D_prior = sum(1.0 for i in range(N) if min(xi_prior[i]) <= B_tilde) / N

        sum_corr = 0.0
        pairs = 0
        for i in range(N):
            di = [xi_prior[i][k] - xi_prior[i][k - 1] for k in range(1, K_prior + 1)]
            mi = sum(di) / K_prior
            for j in range(i + 1, N):
                dj = [xi_prior[j][k] - xi_prior[j][k - 1] for k in range(1, K_prior + 1)]
                mj = sum(dj) / K_prior
                cov = sum((di[k] - mi) * (dj[k] - mj) for k in range(K_prior))
                den = math.sqrt(sum((di[k] - mi) ** 2 for k in range(K_prior)) *
                                sum((dj[k] - mj) ** 2 for k in range(K_prior)))
                sum_corr += (cov / den) if den > 1e-12 else 0.0
                pairs += 1
        rho_prior_plus = max(0.0, sum_corr / pairs) if pairs > 0 else 0.0

        alpha_eff = alpha * (1.0 + D_prior)
        gamma_eff = gamma * (1.0 + rho_prior_plus)

    # 1.7 Compute realized intensive energy H_real on standardized paths
    sum_individual_losses = 0.0
    for i in range(N):
        if min(omega[i]) <= B_tilde:
            sum_individual_losses += alpha_eff
    avg_individual_loss = sum_individual_losses / N

    sum_pairwise_interactions = 0.0
    for i in range(N):
        for j in range(N):
            integral_ij = 0.0
            for m in range(1, K + 1):
                integral_ij += omega[i][m] * omega[j][m] * dt
            sum_pairwise_interactions += gamma_eff * integral_ij
    avg_pairwise_interaction = sum_pairwise_interactions / (N ** 2)

    H_real = avg_individual_loss + 0.5 * avg_pairwise_interaction

    print(f"Estimated per-step drifts mu_hat: {[round(x, 5) for x in mu_hat]}")
    print(f"Stage 1 (Mode 2) -> sigma_hat: {[round(x, 5) for x in sigma_hat]}, B_tilde: {B_tilde:.4f}")
    print(f"Stage 1 (Mode 2) -> alpha_eff: {alpha_eff:.4f}, gamma_eff: {gamma_eff:.4f}, H_real: {H_real:.6f}")

    S = 200  # Number of synthetic Monte Carlo paths
    random.seed(42)  # Fixed seed for reproducibility

    # 2.1 Generate S unit-variance standard Brownian motion paths omega_tilde[s][m] (sigma_0 = 1.0)
    omega_tilde = [[0.0 for m in range(K + 1)] for s in range(S)]
    step_std = 1.0 * math.sqrt(dt)

    for s in range(S):
        omega_tilde[s][0] = 0.0
        for m in range(1, K + 1):
            z = random.gauss(0.0, 1.0)
            omega_tilde[s][m] = omega_tilde[s][m - 1] + step_std * z

    # 2.2 Compute synthetic individual loss vector L (length S) and default indicator d
    L = [0.0 for s in range(S)]
    d = [0.0 for s in range(S)]

    for s in range(S):
        if min(omega_tilde[s]) <= B_tilde:
            L[s] = alpha_eff
            d[s] = 1.0
        else:
            L[s] = 0.0
            d[s] = 0.0

    # 2.3 Compute synthetic pairwise interaction matrix W (size S x S)
    W = [[0.0 for r in range(S)] for s in range(S)]

    for s in range(S):
        for r in range(s, S):
            integral_sr = 0.0
            for m in range(1, K + 1):
                integral_sr += omega_tilde[s][m] * omega_tilde[r][m] * dt
            value = gamma_eff * integral_sr
            W[s][r] = value
            W[r][s] = value

    print(f"Stage 2 (Mode 2) -> Generated {S} paths. Defaulted synthetic paths: {int(sum(d))}/{S}")

    beta_star, w_star = find_beta_star(H_real, L, W)
    E_check, _ = solve_weights_and_energy(beta_star, L, W)

    print(f"Stage 3 (Mode 2) -> Calibrated beta*: {beta_star:.6f}")
    print(f"Stage 3 (Mode 2) -> Energy check E(beta*): {E_check:.6f} vs H_real: {H_real:.6f}")

    result = predict_systemic_crash(k_target, N, w_star, d, L, W, beta_star)

    print("\n--- STAGE 4 (MODE 2) FINAL RESULTS ---")
    print(f"Single-stock equilibrium default prob (p*): {result['p_star']:.6f}")
    print(f"Target crash fraction (q = k/N):            {result['q']:.6f}")
    print(f"Rate function I*(q):                        {result['I_q']:.6f}")
    print(f"Exponent N * I*(q):                         {result['exponent']:.6f}")
    print(f"Underflow flag (>= 700):                    {result['underflow_flag']}")
    print(f"Crash Probability P_N(Crash_{{k,N}}):         {result['crash_probability']:.6e}")
    print(f"Log Crash Probability:                      {result['log_crash_probability']:.6f}")
    return result



def solve_ldp_portfolio(mu_hat, sigma_hat, omega_tilde, v_star, I_q, K, T, B, lambda_risk=1.0, kappa_ldp=0.5, wp=0.3, tolerance=1e-8, max_steps=60, max_stock_weight=1.0):

    try:
        cap = float(max_stock_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_stock_weight must be a number in (0, 1].") from exc
    if not math.isfinite(cap) or not 0 < cap <= 1:
        raise ValueError("max_stock_weight must be greater than 0 and at most 1.")

    N = len(mu_hat)
    S = len(omega_tilde)

    # Step 1: Compute stock-specific worst-case systemic crash probabilities p_i^{LDP}
    # Formula: p_i^{LDP} = sum_s v_star[s] * 1_{min_m (mu_hat[i]*m + sigma_hat[i]*omega_tilde[s][m]) <= B}
    p_ldp = [0.0 for i in range(N)]
    for i in range(N):
        prob_i = 0.0
        for s in range(S):
            # Reconstruct physical log-return curve for stock i along synthetic path s
            min_physical_return = 0.0
            for m in range(K + 1):
                physical_val = (mu_hat[i] * m) + (sigma_hat[i] * omega_tilde[s][m])
                if physical_val < min_physical_return:
                    min_physical_return = physical_val
            if min_physical_return <= B:
                prob_i += v_star[s]
        p_ldp[i] = prob_i

    # Step 2: Compute expected physical return r_hat[i] and tail-adjusted return r_tilde[i]
    # Formula: r_hat[i] = exp(K * mu_hat[i] + 0.5 * sigma_hat[i]^2 * T) - 1
    # Regime-weighted: r_tilde[i] = wp * r_hat[i] - (1-wp) * kappa_ldp * p_ldp[i]
    r_hat = [0.0 for i in range(N)]
    r_tilde = [0.0 for i in range(N)]
    for i in range(N):
        expected_log_ret = (K * mu_hat[i]) + (0.5 * (sigma_hat[i] ** 2) * T)
        r_hat[i] = math.exp(expected_log_ret) - 1.0
        r_tilde[i] = (wp * r_hat[i]) - ((1.0 - wp) * kappa_ldp * p_ldp[i])

    # Step 3: Compute risk aversion Lambda_eff(q) = lambda / (1 + I*(q))
    lambda_eff = lambda_risk / (1.0 + I_q)

    # Evaluate candidate weights pi_i(nu) 
    def candidate_weights(nu):
        weights = [0.0 for i in range(N)]
        for i in range(N):
            numerator = max(0.0, r_tilde[i] - nu)
            denominator = lambda_eff * (sigma_hat[i] ** 2) * T
            unconstrained_weight = numerator / denominator
            weights[i] = min(unconstrained_weight, cap)
        return weights

    # Step 4: Check Case 1 (nu* = 0) vs Case 2 (nu* > 0)
    pi_zero = candidate_weights(0.0)
    total_weight_at_zero = sum(pi_zero)

    if total_weight_at_zero <= 1.0:
        nu_star = 0.0
        pi_star = pi_zero
        pi_cash = 1.0 - total_weight_at_zero
    else:
        nu_low = 0.0
        nu_high = max(r_tilde)
        nu_mid = 0.5 * (nu_low + nu_high)
        pi_star = pi_zero

        for step in range(max_steps):
            nu_mid = 0.5 * (nu_low + nu_high)
            pi_star = candidate_weights(nu_mid)
            total_w = sum(pi_star)

            if abs(total_w - 1.0) < tolerance:
                break
            if total_w > 1.0:
                # Total allocation exceeds 1, we increase Lagrange multiplier nu
                nu_low = nu_mid
            else:
                # Total allocation below 1, we decrease Lagrange multiplier nu
                nu_high = nu_mid

        nu_star = nu_mid
        pi_cash = 0.0

    # Evaluate the objective functional J_LDP(pi) with regime weights wp (normal) and 1-wp (stress)
    def evaluate_objective(weights):
        term_return = 0.0
        term_tail = 0.0
        term_var = 0.0
        for i in range(N):
            term_return += wp * weights[i] * r_hat[i]
            term_tail += (1.0 - wp) * kappa_ldp * weights[i] * p_ldp[i]
            term_var += 0.5 * lambda_eff * (weights[i] ** 2) * (sigma_hat[i] ** 2) * T
        return term_return - term_tail - term_var

    # Compare Mode 3 optimal portfolio vs. Naive 1/N equal-weight portfolio
    pi_naive = [1.0 / N for i in range(N)]
    score_optimal = evaluate_objective(pi_star)
    score_naive = evaluate_objective(pi_naive)

    return {
        "pi_star": pi_star,
        "pi_cash": pi_cash,
        "nu_star": nu_star,
        "r_hat": r_hat,
        "p_ldp": p_ldp,
        "lambda_eff": lambda_eff,
        "score_optimal": score_optimal,
        "score_naive": score_naive,
    }


def run_algorithm_mode3_capped(
    P_prior,
    P,
    N,
    K_prior,
    K,
    k_target,
    lambda_risk=1.0,
    kappa_ldp=0.5,
    B=-0.10,
    max_stock_weight=0.10,
    simulation_paths=200,
    simulation_seed=42,
):
    """Run capped Mode 3 with configurable synthetic-path count and seed."""
    try:
        max_stock_weight = float(max_stock_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError("max_stock_weight must be a number in (0, 1].") from exc
    if not math.isfinite(max_stock_weight) or not 0 < max_stock_weight <= 1:
        raise ValueError("max_stock_weight must be greater than 0 and at most 1.")
    if isinstance(simulation_paths, bool) or not isinstance(simulation_paths, int) or simulation_paths < 2:
        raise ValueError("simulation_paths must be a whole number of at least 2.")
    if isinstance(simulation_seed, bool) or not isinstance(simulation_seed, int):
        raise ValueError("simulation_seed must be a whole number.")
    T = 1.0
    dt = T / K
    alpha = 1.0
    gamma = 0.5

    # 1.1 Estimate per-step drift mu_hat[i] from prior window
    mu_hat = [0.0 for i in range(N)]
    for i in range(N):
        initial_prior_price = P_prior[i][0]
        final_prior_price = P_prior[i][K_prior]
        total_prior_log_return = math.log(final_prior_price / initial_prior_price)
        mu_hat[i] = total_prior_log_return / K_prior if K_prior > 0 else 0.0

    # 1.2 Cumulative log-returns in active window
    Y = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        initial_price = P[i][0]
        for m in range(K + 1):
            Y[i][m] = math.log(P[i][m] / initial_price) if initial_price > 0 else 0.0

    # 1.3 Remove prior linear drift
    omega = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        for m in range(K + 1):
            omega[i][m] = Y[i][m] - (m * mu_hat[i])

    # 1.4 Time increments
    d_omega = [[0.0 for m in range(K + 1)] for i in range(N)]
    for i in range(N):
        for m in range(1, K + 1):
            d_omega[i][m] = omega[i][m] - omega[i][m - 1]

    # 1.5 Idiosyncratic residuals
    epsilon = [[0.0 for m in range(K + 1)] for i in range(N)]
    for m in range(1, K + 1):
        sum_across_stocks = 0.0
        for j in range(N):
            sum_across_stocks += d_omega[j][m]
        market_average = sum_across_stocks / N
        for i in range(N):
            epsilon[i][m] = d_omega[i][m] - market_average

    # 1.6 Individual volatilities sigma_hat[i] & unit-variance standardization
    sigma_hat = [0.0 for i in range(N)]
    for i in range(N):
        sum_squared_epsilon_i = 0.0
        for m in range(1, K + 1):
            sum_squared_epsilon_i += epsilon[i][m] ** 2
        sigma_hat[i] = max(math.sqrt(sum_squared_epsilon_i / (K * dt)), 1e-8)

    sigma_avg = sum(sigma_hat) / N
    B_tilde = B / sigma_avg

    for i in range(N):
        for m in range(K + 1):
            omega[i][m] = omega[i][m] / sigma_hat[i]

    # 1.6b Prior regime statistics (D_prior, rho_prior_plus)
    alpha_eff = alpha
    gamma_eff = gamma
    if K_prior > 0:
        xi_prior = [[0.0 for k in range(K_prior + 1)] for i in range(N)]
        for i in range(N):
            init_p = P_prior[i][0]
            for k in range(K_prior + 1):
                y_p = math.log(P_prior[i][k] / init_p) if init_p > 0 else 0.0
                xi_prior[i][k] = (y_p - k * mu_hat[i]) / sigma_hat[i]

        D_prior = sum(1.0 for i in range(N) if min(xi_prior[i]) <= B_tilde) / N

        sum_corr = 0.0
        pairs = 0
        for i in range(N):
            di = [xi_prior[i][k] - xi_prior[i][k - 1] for k in range(1, K_prior + 1)]
            mi = sum(di) / K_prior
            for j in range(i + 1, N):
                dj = [xi_prior[j][k] - xi_prior[j][k - 1] for k in range(1, K_prior + 1)]
                mj = sum(dj) / K_prior
                cov = sum((di[k] - mi) * (dj[k] - mj) for k in range(K_prior))
                den = math.sqrt(sum((di[k] - mi) ** 2 for k in range(K_prior)) *
                                sum((dj[k] - mj) ** 2 for k in range(K_prior)))
                sum_corr += (cov / den) if den > 1e-12 else 0.0
                pairs += 1
        rho_prior_plus = max(0.0, sum_corr / pairs) if pairs > 0 else 0.0

        alpha_eff = alpha * (1.0 + D_prior)
        gamma_eff = gamma * (1.0 + rho_prior_plus)

    # 1.7 Realized intensive energy H_real
    sum_individual_losses = 0.0
    for i in range(N):
        if min(omega[i]) <= B_tilde:
            sum_individual_losses += alpha_eff
    avg_individual_loss = sum_individual_losses / N

    sum_pairwise_interactions = 0.0
    for i in range(N):
        for j in range(N):
            integral_ij = 0.0
            for m in range(1, K + 1):
                integral_ij += omega[i][m] * omega[j][m] * dt
            sum_pairwise_interactions += gamma_eff * integral_ij
    avg_pairwise_interaction = sum_pairwise_interactions / (N ** 2)

    H_real = avg_individual_loss + 0.5 * avg_pairwise_interaction

    # Stage 2: Unit-variance synthetic grid
    S = simulation_paths
    rng = random.Random(simulation_seed)
    omega_tilde = [[0.0 for m in range(K + 1)] for s in range(S)]
    step_std = 1.0 * math.sqrt(dt)

    for s in range(S):
        omega_tilde[s][0] = 0.0
        for m in range(1, K + 1):
            z = rng.gauss(0.0, 1.0)
            omega_tilde[s][m] = omega_tilde[s][m - 1] + step_std * z

    L = [0.0 for s in range(S)]
    d = [0.0 for s in range(S)]
    for s in range(S):
        if min(omega_tilde[s]) <= B_tilde:
            L[s] = alpha_eff
            d[s] = 1.0

    W = [[0.0 for r in range(S)] for s in range(S)]
    for s in range(S):
        for r in range(s, S):
            integral_sr = 0.0
            for m in range(1, K + 1):
                integral_sr += omega_tilde[s][m] * omega_tilde[r][m] * dt
            value = gamma_eff * integral_sr
            W[s][r] = value
            W[r][s] = value

    # Stage 3: Calibrate beta* and equilibrium weights w*
    beta_star, w_star = find_beta_star(H_real, L, W)

    # Stage 4: Compute crash probability, Sanov rate I*(q), and tilted weights v*
    q = k_target / N
    p_star = compute_default_prob(w_star, d)
    I_q, v_star = find_rate_function_I(q, p_star, w_star, d, L, W, beta_star)
    crash_res = predict_systemic_crash(k_target, N, w_star, d, L, W, beta_star)

    # Stage 5: Compute optimal investment allocation pi* and cash reserve pi_cash*
    # Data-driven regime weight: calculate crash frequency from prior window
    prior_crashes = 0
    for i in range(N):
        init_p = P_prior[i][0]
        min_prior_ret = 0.0
        for k in range(K_prior + 1):
            y_p = math.log(P_prior[i][k] / init_p) if init_p > 0 else 0.0
            prior_ret_normalized = (y_p - k * mu_hat[i]) / sigma_hat[i]
            if prior_ret_normalized < min_prior_ret:
                min_prior_ret = prior_ret_normalized
        if min_prior_ret <= B_tilde:
            prior_crashes += 1
    
    crash_frequency = prior_crashes / N if N > 0 else 0.0
    wp_calibrated = 1.0 - crash_frequency
    
    port_res = solve_ldp_portfolio(
        mu_hat, sigma_hat, omega_tilde, v_star, I_q, K, T, B,
        lambda_risk=lambda_risk, kappa_ldp=kappa_ldp, wp=wp_calibrated,
        max_stock_weight=max_stock_weight,
    )
    
    print(f"Prior window crash frequency:               {crash_frequency:.4f}")
    print(f"Calibrated regime weight wp (normal):       {wp_calibrated:.4f}")
    print(f"Stress regime weight (1-wp):                {1.0 - wp_calibrated:.4f}")

    print("\n--- STAGE 5 (MODE 3) PORTFOLIO OPTIMIZATION RESULTS ---")
    print(f"Maximum Stock Weight:                       {max_stock_weight:.1%}")
    print(f"Systemic Crash Rate I*(q):                  {I_q:.6f}")
    print(f"Effective Risk Aversion Lambda_eff(q):      {port_res['lambda_eff']:.6f}")
    print(f"Budget Lagrange Multiplier nu*:             {port_res['nu_star']:.6f}")
    print(f"Optimal Stock Weights pi*:                  {[round(w, 4) for w in port_res['pi_star']]}")
    print(f"Safe Cash Reserve pi_cash*:                 {port_res['pi_cash']:.4f}")
    print(f"Mode 3 Objective Score J_LDP(pi*):          {port_res['score_optimal']:.6f}")
    print(f"Naive 1/N Objective Score J_LDP(1/N):       {port_res['score_naive']:.6f}")

    return port_res
