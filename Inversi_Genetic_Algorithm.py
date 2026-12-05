import numpy as np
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
    """Fungsi objektif yang disamakan persis dengan PSO."""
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

def run_genetic_algorithm(freq, amp_obs, vs_min, vs_max, h_min, h_max,
                          qs, pop_size, n_iter, cx_rate, mut_prob,
                          seed=None, scale_bounds=(0.1, 5.0),
                          allow_velocity_inversion=False, vp_vs_ratio=1.73):
    """Algoritma Genetika dengan logika yang sudah disamakan dengan PSO."""
    rng = np.random.default_rng(seed)
    n_layers = len(vs_min)
    n_h = n_layers - 1
    dim = n_layers + n_h + 1  # +1 untuk scale_factor
    eps = 1e-6

    # Batas: [Vs] + [h_sedimen] + [scale_factor]
    lb = np.array(list(vs_min) + list(h_min[:n_h]) + [scale_bounds[0]], dtype=float)
    ub = np.array(list(vs_max) + list(h_max[:n_h]) + [scale_bounds[1]], dtype=float)
    span = np.where((ub - lb) > eps, ub - lb, eps)

    h_smart = get_smart_initial_guess(freq, amp_obs, vs_min, vs_max, h_min, h_max, n_layers)
    if len(h_smart) != n_h:
        h_smart = list(np.clip(np.mean([h_min[:n_h], h_max[:n_h]], axis=0), lb[n_layers:n_layers+n_h], ub[n_layers:n_layers+n_h]))

    # --- INISIALISASI POPULASI ---
    population = np.zeros((pop_size, dim))
    for i in range(pop_size):
        vs_init = lb[:n_layers] + rng.random(n_layers) * span[:n_layers]
        h_noise = rng.normal(0, 0.1, n_h) * span[n_layers:n_layers+n_h]
        h_init = np.clip(np.asarray(h_smart) + h_noise, lb[n_layers:n_layers+n_h], ub[n_layers:n_layers+n_h])
        scale_init = rng.uniform(lb[-1], ub[-1])
        population[i] = np.concatenate([vs_init, h_init, [scale_init]])

    def assemble_h(h_sed):
        return list(h_sed) + [500.0]

    def evaluate_ind(ind):
        vs = ind[:n_layers].tolist()
        h_sed = ind[n_layers:n_layers+n_h].tolist()
        scale = ind[-1]
        return evaluate(vs, assemble_h(h_sed), scale, freq, amp_obs, eps, qs, None,
                        vs_min, vs_max, h_min, h_max, allow_velocity_inversion, vp_vs_ratio)

    best_error = np.inf
    best_ind = None
    best_curve = None
    error_curve = []

    # --- ITERASI GA ---
    for gen in range(n_iter):
        scores = np.empty(pop_size)
        for i in range(pop_size):
            err, _ = evaluate_ind(population[i])
            scores[i] = err

        idx = int(np.argmin(scores))
        if scores[idx] < best_error:
            best_error = float(scores[idx])
            best_ind = population[idx].copy()
            _, best_curve = evaluate_ind(best_ind)

        error_curve.append(best_error)

        # Elitisme
        sorted_idx = np.argsort(scores)
        n_elite = max(2, pop_size // 20)
        new_pop = [population[i].copy() for i in sorted_idx[:n_elite]]

        cooling = 0.1 + 0.9 * (1.0 - gen / max(1, n_iter - 1))
        base_sigma = 0.1 * span

        # Reproduksi
        while len(new_pop) < pop_size:
            # Tournament Selection
            i1, i2 = rng.integers(0, pop_size, 2)
            p1 = population[i1] if scores[i1] < scores[i2] else population[i2]
            i3, i4 = rng.integers(0, pop_size, 2)
            p2 = population[i3] if scores[i3] < scores[i4] else population[i4]

            child = p1.copy()
            # Crossover
            mask = rng.random(dim) < cx_rate
            child[mask] = p2[mask]

            # Mutasi
            mut_mask = rng.random(dim) < mut_prob
            sigma = base_sigma * (0.2 + 0.8 * cooling)
            child[mut_mask] += rng.normal(0, 1, np.sum(mut_mask)) * sigma[mut_mask]

            child = np.clip(child, lb, ub)
            new_pop.append(child)

        population = np.array(new_pop)

        if gen % max(1, n_iter // 10) == 0 or gen == n_iter - 1:
            print(f"[GA] Gen {gen+1}/{n_iter} best={best_error:.6f}")

    best_vs = best_ind[:n_layers].tolist()
    best_h_sed = best_ind[n_layers:n_layers+n_h].tolist()
    best_thickness = best_h_sed + [np.nan]
    best_scale = float(best_ind[-1])

    return best_error, best_curve, best_vs, best_thickness, best_scale, error_curve