import numpy as np

try:
    from numba import njit
    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):
        def wrapper(f):
            return f
        return wrapper


@njit(cache=True, fastmath=True)
def _hvsr_kernel_numba(freq, h, vs_c, vp_c, rho, vs_hs_real, vp_hs_real, n_layers):
    nf = freq.shape[0]
    out = np.empty(nf, dtype=np.float64)
    eps = 1e-12

    vs_hs = vs_c[n_layers - 1]
    vp_hs = vp_c[n_layers - 1]
    rho_hs = rho[n_layers - 1]
    z_s_hs = rho_hs * vs_hs
    z_p_hs = rho_hs * vp_hs
    scale = np.sqrt(vp_hs_real / (vs_hs_real + eps))

    for i in range(nf):
        f = freq[i]
        if f <= 0.0:
            out[i] = 1.0
            continue
        w = 2.0 * np.pi * f

        z_eff_s = z_s_hs
        for j in range(n_layers - 2, -1, -1):
            kj = w / vs_c[j]
            kh = kj * h[j]
            tan_kh = np.tan(kh)
            zj = rho[j] * vs_c[j]
            num = z_eff_s - 1j * zj * tan_kh
            den = zj - 1j * z_eff_s * tan_kh
            if abs(den) < 1e-15:
                z_eff_s = zj
            else:
                z_eff_s = zj * num / den
        tf_s = 2.0 * z_s_hs / (z_s_hs + z_eff_s + eps)

        z_eff_p = z_p_hs
        for j in range(n_layers - 2, -1, -1):
            kj = w / vp_c[j]
            kh = kj * h[j]
            tan_kh = np.tan(kh)
            zj = rho[j] * vp_c[j]
            num = z_eff_p - 1j * zj * tan_kh
            den = zj - 1j * z_eff_p * tan_kh
            if abs(den) < 1e-15:
                z_eff_p = zj
            else:
                z_eff_p = zj * num / den
        tf_p = 2.0 * z_p_hs / (z_p_hs + z_eff_p + eps)

        val = scale * abs(tf_s) / (abs(tf_p) + eps)
        if not np.isfinite(val):
            val = 1.0
        if val < 0.1:
            val = 0.1
        out[i] = val

    return out


def _hvsr_kernel_numpy(freq, h, vs_c, vp_c, rho, vs_hs_real, vp_hs_real, n_layers):
    eps = 1e-12
    nf = len(freq)
    out = np.ones(nf, dtype=float)

    vs_hs = vs_c[-1]
    vp_hs = vp_c[-1]
    rho_hs = rho[-1]
    z_s_hs = rho_hs * vs_hs
    z_p_hs = rho_hs * vp_hs

    valid = freq > 0
    if not np.any(valid):
        return out

    w = 2.0 * np.pi * freq

    z_eff_s = np.full(nf, z_s_hs, dtype=complex)
    for j in range(n_layers - 2, -1, -1):
        kh = w * h[j] / vs_c[j]
        tan_kh = np.tan(kh)
        zj = rho[j] * vs_c[j]
        num = z_eff_s - 1j * zj * tan_kh
        den = zj - 1j * z_eff_s * tan_kh
        safe = np.abs(den) > 1e-15
        z_eff_s = np.where(safe, zj * num / (den + eps), zj)
    tf_s = 2.0 * z_s_hs / (z_s_hs + z_eff_s + eps)

    z_eff_p = np.full(nf, z_p_hs, dtype=complex)
    for j in range(n_layers - 2, -1, -1):
        kh = w * h[j] / vp_c[j]
        tan_kh = np.tan(kh)
        zj = rho[j] * vp_c[j]
        num = z_eff_p - 1j * zj * tan_kh
        den = zj - 1j * z_eff_p * tan_kh
        safe = np.abs(den) > 1e-15
        z_eff_p = np.where(safe, zj * num / (den + eps), zj)
    tf_p = 2.0 * z_p_hs / (z_p_hs + z_eff_p + eps)

    scale = np.sqrt(vp_hs_real / (vs_hs_real + eps))
    hvsr = scale * np.abs(tf_s) / (np.abs(tf_p) + eps)
    hvsr = np.where(np.isfinite(hvsr), hvsr, 1.0)
    hvsr = np.clip(hvsr, 0.1, None)
    out[valid] = hvsr[valid]
    return out


def compute_hvsr_model(thicknesses, vs_values, densities, freq_array,
                       normalize: bool = False, qs_values=None,
                       vp_values=None, damping=None,
                       vp_vs_ratio: float = 1.73):
    """
    Model forward HVSR diffuse-field body-wave (Kawase et al., 2011).

    Parameter
    ----------
    vp_vs_ratio : float
        Rasio Vp/Vs jika `vp_values` tidak diberikan. Default 1.73 (Poisson solid).
        Untuk batuan jenuh air, gunakan 1.9–2.2. Untuk tanah jenuh, 2.0–2.5.
    """
    freq = np.ascontiguousarray(freq_array, dtype=np.float64)
    h = np.ascontiguousarray(thicknesses, dtype=np.float64)
    vs = np.ascontiguousarray(vs_values, dtype=np.float64)
    rho = np.ascontiguousarray(densities, dtype=np.float64)
    n = len(vs)
    eps = 1e-12

    if n < 2:
        raise ValueError("Minimal 2 lapisan (1 lapisan + half-space).")

    if vp_values is None:
        vp = float(vp_vs_ratio) * vs
    else:
        vp = np.ascontiguousarray(vp_values, dtype=np.float64)
        if len(vp) != n:
            raise ValueError("Panjang vp_values harus sama dengan vs_values.")

    if damping is not None:
        h_damp = np.ascontiguousarray(damping, dtype=np.float64)
    elif qs_values is not None:
        qs = np.asarray(qs_values, dtype=np.float64)
        h_damp = 1.0 / (2.0 * qs + eps)
    else:
        h_damp = np.full(n, 0.02)

    vs_c = vs * np.sqrt(1.0 + 2.0j * h_damp)
    vp_c = vp * np.sqrt(1.0 + 2.0j * h_damp)

    vs_hs_real = float(np.real(vs_c[-1]))
    vp_hs_real = float(np.real(vp_c[-1]))

    if _NUMBA_AVAILABLE:
        hvsr = _hvsr_kernel_numba(freq, h, vs_c, vp_c, rho, vs_hs_real, vp_hs_real, n)
    else:
        hvsr = _hvsr_kernel_numpy(freq, h, vs_c, vp_c, rho, vs_hs_real, vp_hs_real, n)

    if normalize:
        mx = np.max(hvsr)
        if mx > eps:
            hvsr = hvsr / mx

    return hvsr