import numpy as np
from typing import List, Tuple
from hvsr_model import compute_hvsr_model

def get_smart_initial_guess(freq, amp_obs, vs_min, vs_max, h_min, h_max, n_layers):
    f0_obs = freq[np.argmax(amp_obs)]
    vs_avg_guess = np.mean([(vs_min[i] + vs_max[i]) / 2 for i in range(n_layers)])
    H_guess = vs_avg_guess / (4.0 * f0_obs + 1e-6)
    n_sed = n_layers - 1
    if n_sed <= 0:
        return []
    weights = np.linspace(0.5, 1.5, n_sed)
    weights = weights / np.sum(weights)
    h_guess = np.array([H_guess * w for w in weights])
    h_guess = np.clip(h_guess, h_min[:n_sed], h_max[:n_sed])
    return list(h_guess)

def _densities_from_vs(vs_arr):
    rho = 0.31 * np.asarray(vs_arr) + 1070.0
    return np.clip(rho, 1800.0, 2700.0)

def evaluate(vs, h_full, scale_factor, freq, amp_obs, eps, qs=None, vp=None,
             vs_min=None, vs_max=None, h_min=None, h_max=None,
             allow_velocity_inversion=False, vp_vs_ratio=1.73):
    densities = _densities_from_vs(vs)
    model = compute_hvsr_model(h_full, vs, densities, freq, normalize=False,
                               qs_values=qs, vp_values=vp,
                               vp_vs_ratio=vp_vs_ratio)
    model = model * scale_factor
    model = np.nan_to_num(model, nan=1.0, posinf=1.0, neginf=1.0)
    obs = np.nan_to_num(amp_obs, nan=1.0, posinf=1.0, neginf=1.0)

    model_n = model / (np.max(model) + eps)
    obs_n = obs / (np.max(obs) + eps)
    log_err = np.mean((np.log10(obs_n + eps) - np.log10(model_n + eps)) ** 2)
    scale_err = np.mean((obs - model) ** 2) / (np.max(obs) ** 2 + eps)

    penalty = 0.0
    vs_arr = np.asarray(vs, dtype=float)
    if vs_min is not None and vs_max is not None:
        penalty += 1e-4 * np.sum(np.clip(np.asarray(vs_min) - vs_arr, 0, None))
        penalty += 1e-4 * np.sum(np.clip(vs_arr - np.asarray(vs_max), 0, None))

    h_sed = np.asarray(h_full, dtype=float)[:-1]
    if h_min is not None and h_max is not None:
        h_min_arr = np.asarray(h_min, dtype=float)
        h_max_arr = np.asarray(h_max, dtype=float)
        if len(h_min_arr) == len(h_sed) + 1:
            h_min_arr = h_min_arr[:-1]
        if len(h_max_arr) == len(h_sed) + 1:
            h_max_arr = h_max_arr[:-1]
        if len(h_min_arr) == len(h_sed) and len(h_max_arr) == len(h_sed):
            penalty += 1e-4 * np.sum(np.clip(h_min_arr - h_sed, 0, None))
            penalty += 1e-4 * np.sum(np.clip(h_sed - h_max_arr, 0, None))

    if not allow_velocity_inversion and len(vs_arr) > 1:
        diffs = np.diff(vs_arr)
        threshold = 0.10 * vs_arr[:-1]
        viol = np.clip(-diffs - threshold, 0, None)
        penalty += 1e-3 * np.sum(viol) / (np.mean(vs_arr) + eps)

    error = 0.5 * log_err + 0.5 * scale_err + penalty
    return error, model

def run_pso_inversion(freq: np.ndarray, amp_obs: np.ndarray,
                      vs_min: List[float], vs_max: List[float],
                      h_min: List[float], h_max: List[float],
                      vp_values: List[float], qs: List[float],
                      n_particle: int, n_iter: int,
                      W: float, Cp: float, Cg: float,
                      seed: int = None,
                      scale_bounds: Tuple[float, float] = (0.1, 5.0),
                      allow_velocity_inversion: bool = False,
                      vp_vs_ratio: float = 1.73) -> \
        Tuple[float, np.ndarray, List[float], List[float], float, List[float]]:

    rng = np.random.default_rng(seed)
    n_layers = len(vs_min)
    n_h = n_layers - 1
    dim = n_layers + n_h + 1
    eps = 1e-6

    lb = np.array(list(vs_min) + list(h_min[:n_h]) + [scale_bounds[0]], dtype=float)
    ub = np.array(list(vs_max) + list(h_max[:n_h]) + [scale_bounds[1]], dtype=float)
    span = np.where((ub - lb) > eps, ub - lb, eps)

    v_max = 0.15 * span
    v_max[:n_layers] = np.minimum(v_max[:n_layers], 50.0)
    v_max[n_layers:n_layers+n_h] = np.minimum(v_max[n_layers:n_layers+n_h], 2.0)
    v_max[-1] = 0.2

    h_smart = get_smart_initial_guess(freq, amp_obs, vs_min, vs_max, h_min, h_max, n_layers)
    if len(h_smart) != n_h:
        h_smart = list(np.clip(
            np.mean([h_min[:n_h], h_max[:n_h]], axis=0),
            lb[n_layers:n_layers+n_h], ub[n_layers:n_layers+n_h]))

    particles = np.zeros((n_particle, dim))
    velocities = np.zeros_like(particles)
    jitter = 0.05 * span
    for i in range(n_particle):
        vs_init = lb[:n_layers] + rng.random(n_layers) * span[:n_layers]
        h_noise = rng.normal(0, 0.1, n_h) * span[n_layers:n_layers+n_h]
        h_init = np.clip(np.asarray(h_smart) + h_noise,
                         lb[n_layers:n_layers+n_h], ub[n_layers:n_layers+n_h])
        scale_init = rng.uniform(0.5, 2.5)
        particles[i] = np.concatenate([vs_init, h_init, [scale_init]])
        particles[i] += rng.uniform(-1, 1, dim) * jitter
        particles[i] = np.clip(particles[i], lb, ub)
        velocities[i] = rng.uniform(-1, 1, dim) * v_max

    def assemble_h(h_sed):
        return list(h_sed) + [500.0]

    p_best = particles.copy()
    p_best_error = np.full(n_particle, np.inf)

    for i in range(n_particle):
        vs_i = particles[i, :n_layers].tolist()
        h_sed_i = particles[i, n_layers:n_layers+n_h].tolist()
        scale_i = particles[i, -1]
        err, _ = evaluate(vs_i, assemble_h(h_sed_i), scale_i,
                          freq, amp_obs, eps, qs, vp_values,
                          vs_min, vs_max, h_min, h_max,
                          allow_velocity_inversion, vp_vs_ratio)
        p_best_error[i] = err

    idx = int(np.argmin(p_best_error))
    best_error = float(p_best_error[idx])
    g_best = p_best[idx].copy()
    _, best_curve = evaluate(g_best[:n_layers].tolist(),
                             assemble_h(g_best[n_layers:n_layers+n_h].tolist()),
                             g_best[-1], freq, amp_obs, eps, qs, vp_values,
                             vs_min, vs_max, h_min, h_max,
                             allow_velocity_inversion, vp_vs_ratio)
    best_model = (g_best.copy(), best_curve.copy())

    error_curve = []
    stagnation = 0

    for gen in range(n_iter):
        for i in range(n_particle):
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            cognitive = Cp * r1 * (p_best[i] - particles[i])
            social = Cg * r2 * (g_best - particles[i])
            velocities[i] = W * velocities[i] + cognitive + social
            velocities[i] = np.clip(velocities[i], -v_max, v_max)
            particles[i] += velocities[i]
            particles[i] = np.clip(particles[i], lb, ub)

            vs_i = particles[i, :n_layers].tolist()
            h_sed_i = particles[i, n_layers:n_layers+n_h].tolist()
            scale_i = particles[i, -1]
            err, _ = evaluate(vs_i, assemble_h(h_sed_i), scale_i,
                              freq, amp_obs, eps, qs, vp_values,
                              vs_min, vs_max, h_min, h_max,
                              allow_velocity_inversion, vp_vs_ratio)

            if err < p_best_error[i]:
                p_best[i] = particles[i].copy()
                p_best_error[i] = err

        idx = int(np.argmin(p_best_error))
        if p_best_error[idx] < best_error:
            best_error = float(p_best_error[idx])
            g_best = p_best[idx].copy()
            _, best_curve = evaluate(g_best[:n_layers].tolist(),
                                     assemble_h(g_best[n_layers:n_layers+n_h].tolist()),
                                     g_best[-1], freq, amp_obs, eps, qs, vp_values,
                                     vs_min, vs_max, h_min, h_max,
                                     allow_velocity_inversion, vp_vs_ratio)
            best_model = (g_best.copy(), best_curve.copy())

        error_curve.append(best_error)

        if gen > 0:
            rel_improve = abs(error_curve[-1] - error_curve[-2]) / (abs(error_curve[-2]) + eps)
            if rel_improve < 1e-4:
                stagnation += 1
            else:
                stagnation = 0
            if stagnation >= 15:
                break

    best_pos, best_curve = best_model
    best_vs = best_pos[:n_layers].tolist()
    best_h_sed = best_pos[n_layers:n_layers+n_h].tolist()
    best_thickness = best_h_sed + [np.nan]
    best_scale = float(best_pos[-1])

    return best_error, best_curve, best_vs, best_thickness, best_scale, error_curve


def compute_resolution_matrix(best_vs, best_h_sed, best_scale, freq, amp_obs,
                              qs, vs_min, vs_max, h_min, h_max,
                              allow_velocity_inversion, vp_vs_ratio,
                              rel_step=0.01):
    n_layers = len(best_vs)
    n_h = n_layers - 1
    n_params = n_layers + n_h + 1

    def full_model(vs, h_sed, scale):
        h_full = list(h_sed) + [500.0]
        _, m = evaluate(vs, h_full, scale, freq, amp_obs, 1e-6, qs, None,
                        vs_min, vs_max, h_min, h_max,
                        allow_velocity_inversion, vp_vs_ratio)
        return m

    base = np.array(list(best_vs) + list(best_h_sed) + [best_scale])
    model0 = full_model(best_vs, best_h_sed, best_scale)
    n_freq = len(freq)
    J = np.zeros((n_freq, n_params))

    for k in range(n_params):
        step = rel_step * max(abs(base[k]), 1e-3)
        pert = base.copy()
        pert[k] += step
        vs_k = pert[:n_layers].tolist()
        h_k = pert[n_layers:n_layers+n_h].tolist()
        s_k = pert[-1]
        model_k = full_model(vs_k, h_k, s_k)
        J[:, k] = (model_k - model0) / step

    JtJ = J.T @ J
    lam = 1e-6 * np.trace(JtJ) / n_params
    try:
        R = np.linalg.solve(JtJ + lam * np.eye(n_params), JtJ)
    except np.linalg.LinAlgError:
        R = np.linalg.pinv(JtJ + lam * np.eye(n_params)) @ JtJ

    names = [f"Vs{i+1}" for i in range(n_layers)] + \
            [f"H{i+1}" for i in range(n_h)] + ["scale"]
    return R, names

def run_bootstrap(freq, amp_obs, vs_min, vs_max, h_min, h_max, qs,
                  n_particle, n_iter, W, Cp, Cg,
                  n_runs=30, scale_bounds=(0.1, 5.0),
                  allow_velocity_inversion=False, vp_vs_ratio=1.73,
                  error_factor=1.5):
    results = []
    best_err = np.inf
    for r in range(n_runs):
        err, m_amp, m_vs, m_h, m_scale, err_curve = run_pso_inversion(
            freq, amp_obs, vs_min, vs_max, h_min, h_max,
            None, qs, n_particle, n_iter, W, Cp, Cg,
            seed=None, scale_bounds=scale_bounds,
            allow_velocity_inversion=allow_velocity_inversion,
            vp_vs_ratio=vp_vs_ratio)
        results.append({
            'error': err, 'model_amp': m_amp, 'vs': m_vs,
            'thickness': m_h, 'scale': m_scale, 'err_curve': err_curve,
        })
        if err < best_err:
            best_err = err

    threshold = error_factor * best_err
    accepted = [r for r in results if r['error'] <= threshold]
    if not accepted:
        accepted = [min(results, key=lambda x: x['error'])]

    vs_samples = np.array([r['vs'] for r in accepted])
    h_samples = np.array([
        [h if not (isinstance(h, float) and np.isnan(h)) else np.nan
         for h in r['thickness']] for r in accepted
    ])
    scale_samples = np.array([r['scale'] for r in accepted])

    return {
        'all_results': results,
        'accepted': accepted,
        'vs_samples': vs_samples,
        'h_samples': h_samples,
        'scale_samples': scale_samples,
        'best': min(results, key=lambda x: x['error']),
        'threshold': threshold,
        'n_runs': n_runs,
        'n_accepted': len(accepted),
    }