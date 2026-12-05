import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time
import io
import os
import json
import zipfile
from dotenv import load_dotenv
from openai import OpenAI

from Inversi_PSO import run_pso_inversion, compute_resolution_matrix, run_bootstrap
from Inversi_Genetic_Algorithm import run_genetic_algorithm

# --- LOAD ENVIRONMENT VARIABLES ---
load_dotenv(override=True)
GROQ_API_KEY = ""
try:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
if GROQ_API_KEY:
    GROQ_API_KEY = GROQ_API_KEY.strip().replace('"', '').replace("'", "")

st.set_page_config(page_title="Inversi HVSR", page_icon="🌍", layout="wide")

st.markdown("""
<style>
    .stButton>button { width: 100%; border-radius: 8px; font-weight: bold; }
    .block-container { padding-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# ---------- Session State ----------
defaults = {
    'freq': None, 'amp': None, 'results': None, 'resolution': None, 'bootstrap': None,
    'is_running': False, 'method': 'PSO',
    'vs_min_str': "100, 150, 200, 250, 300", 'vs_max_str': "500, 800, 1200, 1500, 2000",
    'h_min_str': "1.0, 1.0, 1.0, 1.0", 'h_max_str': "50.0, 50.0, 50.0, 50.0",
    'qs_str': "10, 10, 10, 10, 10", 'scale_min': 0.1, 'scale_max': 5.0,
    'fig_hvsr': None, 'fig_err': None, 'fig_vs': None, 'fig_R': None, 'csv_data': None
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ---------- Fungsi Bantuan ----------
def parse_list(s):
    try:
        return [float(x.strip()) for x in s.split(',')]
    except:
        return None

def validate_inputs(vs_min, vs_max, h_min, h_max, qs, n_layers, n_sed):
    if None in [vs_min, vs_max, h_min, h_max, qs]:
        return "Format angka salah. Pastikan dipisahkan dengan koma."
    if len(vs_min) != n_layers or len(vs_max) != n_layers:
        return f"Jumlah Vs harus {n_layers} lapisan."
    if len(h_min) != n_sed or len(h_max) != n_sed:
        return f"Jumlah H harus {n_sed} (karena 1 lapisan bawah adalah batuan dasar)."
    if len(qs) != n_layers:
        return f"Jumlah Qs harus {n_layers} lapisan."
    return None

def reset_app():
    for k in list(st.session_state.keys()):
        del st.session_state[k]
    st.rerun()

# ---------- Sidebar ----------
with st.sidebar:
    if GROQ_API_KEY:
        st.caption(f"🔑 API Key terdeteksi: `{GROQ_API_KEY[:4]}...`")
    else:
        st.error("🔑 API Key Groq KOSONG.")

    st.header("📂 Load Data")
    uploaded_file = st.file_uploader(
        "Upload data HVSR (.dat/.txt)", type=['dat', 'txt'],
        disabled=st.session_state.is_running,
        help="Pilih file berisi 2 kolom: Frekuensi (Hz) dan Amplitudo H/V."
    )
    if uploaded_file is not None and not st.session_state.is_running:
        try:
            data = np.loadtxt(uploaded_file)
            st.session_state.freq = data[:, 0]
            st.session_state.amp = data[:, 1]
            st.session_state.results = None
            st.session_state.fig_hvsr = None
            st.session_state.fig_err = None
            st.session_state.fig_vs = None
            st.session_state.csv_data = None
            st.success("Data berhasil dimuat!")
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")

    st.divider()
    st.header("⚙️ Parameter Model")

    method = st.radio(
        "Pilih Algoritma Optimasi", ["PSO", "Genetic Algorithm (GA)"],
        index=0 if st.session_state.method == "PSO" else 1,
        disabled=st.session_state.is_running,
        help="PSO: Kawanan burung. GA: Evolusi biologi."
    )
    st.session_state.method = "PSO" if method == "PSO" else "GA"

    n_layers = st.number_input(
        "Jumlah Lapisan Tanah", min_value=2, max_value=10, value=5, step=1,
        disabled=st.session_state.is_running,
        help="Total lapisan. Lapisan paling bawah = batuan dasar (Half-Space)."
    )
    n_sed = n_layers - 1

    st.subheader("🎯 Bantuan Pengisian")
    metode_input = st.radio(
        "Pilih Metode Input", 
        ["Isi Manual", "Otomatis (Rumus Cepat)", "AI (Rekomendasi Cerdas)"], 
        horizontal=False,
        disabled=st.session_state.is_running,
        help="Manual: isi sendiri. Otomatis: estimasi rumus. AI: AI membaca pola kurva."
    )

    def ai_suggest_parameters(freq, amp, n_layers, api_key):
        try:
            client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)
            idx = np.linspace(0, len(freq)-1, 20).astype(int)
            sample_freq = [round(f, 2) for f in freq[idx]]
            sample_amp = [round(a, 2) for a in amp[idx]]
            f0 = freq[np.argmax(amp)]
            A_peak = np.max(amp)
            
            prompt = f"""
            Anda ahli geofisika HVSR.
            Data: f0 = {f0:.2f} Hz, Amplitudo = {A_peak:.2f}.
            Sampel titik (Freq, Amp): {list(zip(sample_freq, sample_amp))}.
            
            Berikan rekomendasi batas parameter inversi (Vs_min, Vs_max, H_min, H_max) untuk {n_layers} lapisan.
            Output HARUS JSON valid:
            {{
                "vs_min": [list {n_layers} angka],
                "vs_max": [list {n_layers} angka],
                "h_min": [list {n_layers-1} angka],
                "h_max": [list {n_layers-1} angka]
            }}
            """
            response = client.chat.completions.create(
                model="openai/gpt-oss-120b",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            st.error(f"AI Gagal menganalisis: {e}")
            return None

    if metode_input == "Otomatis (Rumus Cepat)":
        if st.button("✨ Hitung Otomatis dari f0 & A0", type="secondary", disabled=st.session_state.is_running):
            if st.session_state.freq is None:
                st.error("Muat data HVSR terlebih dahulu!")
            else:
                f = st.session_state.freq
                a = st.session_state.amp
                f0 = float(f[np.argmax(a)])
                A_peak = float(np.max(a))
                if A_peak > 4.0:
                    vs_min = [100, 150, 200, 250, 300]; vs_max = [400, 700, 1000, 1800, 3000]
                elif A_peak > 2.5:
                    vs_min = [150, 200, 300, 400, 500]; vs_max = [500, 800, 1200, 1800, 2500]
                else:
                    vs_min = [200, 300, 400, 500, 600]; vs_max = [600, 900, 1300, 1800, 2200]
                vs_min = (vs_min * n_layers)[:n_layers]; vs_max = (vs_max * n_layers)[:n_layers]
                vs_avg = float(np.mean([(vs_min[i] + vs_max[i]) / 2 for i in range(n_layers)]))
                H_total = vs_avg / (4.0 * f0 + 1e-6)
                w = np.linspace(0.5, 1.5, n_sed); w /= w.sum(); h_target = H_total * w
                h_min = np.maximum(0.5, 0.3 * h_target); h_max = np.maximum(h_min + 0.1, 2.0 * h_target)
                
                st.session_state.vs_min_str = ", ".join(f"{v:.0f}" for v in vs_min)
                st.session_state.vs_max_str = ", ".join(f"{v:.0f}" for v in vs_max)
                st.session_state.h_min_str = ", ".join(f"{v:.1f}" for v in h_min)
                st.session_state.h_max_str = ", ".join(f"{v:.1f}" for v in h_max)
                st.session_state.qs_str = ", ".join(["10"] * n_layers)
                st.session_state.scale_min = 0.5
                st.session_state.scale_max = float(max(2.0, 1.2 * A_peak))
                st.success(f"Berhasil dihitung! f0 = {f0:.2f} Hz, Amplitudo Puncak = {A_peak:.2f}")

    elif metode_input == "AI (Rekomendasi Cerdas)":
        if not GROQ_API_KEY:
            st.warning("⚠️ API Key Groq belum diatur.")
        else:
            if st.button("🤖 Minta AI Menentukan Parameter", type="secondary", disabled=st.session_state.is_running):
                if st.session_state.freq is None:
                    st.error("Muat data HVSR terlebih dahulu!")
                else:
                    with st.spinner("AI sedang menganalisis bentuk kurva..."):
                        data = ai_suggest_parameters(st.session_state.freq, st.session_state.amp, n_layers, GROQ_API_KEY)
                        if data:
                            st.session_state.vs_min_str = ", ".join(map(str, data['vs_min']))
                            st.session_state.vs_max_str = ", ".join(map(str, data['vs_max']))
                            st.session_state.h_min_str = ", ".join(map(str, data['h_min']))
                            st.session_state.h_max_str = ", ".join(map(str, data['h_max']))
                            st.session_state.qs_str = ", ".join(["10"] * n_layers)
                            st.session_state.scale_min = 0.5
                            st.session_state.scale_max = 3.0
                            st.success("🤖 AI berhasil memberikan rekomendasi parameter!")

    disabled = (metode_input != "Isi Manual") or st.session_state.is_running

    st.subheader("1. Kecepatan Gelombang (Vs)")
    vs_min_str = st.text_input(
        "Batas Bawah Vs (m/s)", st.session_state.vs_min_str, disabled=disabled,
        help="Kecepatan gelombang geser paling lambat untuk tiap lapisan."
    )
    vs_max_str = st.text_input(
        "Batas Atas Vs (m/s)", st.session_state.vs_max_str, disabled=disabled,
        help="Kecepatan gelombang geser paling cepat untuk tiap lapisan."
    )

    st.subheader(f"2. Ketebalan Sedimen (H) - {n_sed} Lapisan")
    h_min_str = st.text_input(
        "Ketebalan Minimum (meter)", st.session_state.h_min_str, disabled=disabled,
        help="Tebakan paling tipis untuk tiap lapisan sedimen."
    )
    h_max_str = st.text_input(
        "Ketebalan Maksimum (meter)", st.session_state.h_max_str, disabled=disabled,
        help="Tebakan paling tebal untuk tiap lapisan sedimen."
    )

    st.subheader("3. Karakteristik Batuan")
    qs_str = st.text_input(
        "Faktor Kualitas (Qs)", st.session_state.qs_str, disabled=disabled,
        help="Angka tinggi (20-30) = batuan keras. Angka rendah (5-10) = tanah lunak."
    )
    
    vp_vs_ratio = st.slider(
        "Rasio Vp/Vs", 1.5, 2.5, 1.73, 0.01, disabled=st.session_state.is_running,
        help="1.73 untuk batuan kering. 1.9 - 2.2 untuk tanah jenuh air."
    )
    
    # Teks diubah agar lebih mudah dipahami
    allow_v_inv = st.toggle(
        "Deteksi Lapisan Lembek di Bawah Tanah Keras", value=False, disabled=st.session_state.is_running,
        help="Aktifkan HANYA JIKA data menunjukkan ada lapisan lunak yang terjepit di bawah lapisan keras."
    )

    st.subheader(f"4. Pengaturan {st.session_state.method}")
    col1, col2 = st.columns(2)
    with col1:
        if st.session_state.method == "PSO":
            n_particle = st.number_input("Jumlah Partikel", value=100, step=10, disabled=st.session_state.is_running)
            W = st.number_input("Inersia (W)", value=0.7, step=0.1, disabled=st.session_state.is_running)
            Cp = st.number_input("Kognitif (Cp)", value=1.5, step=0.1, disabled=st.session_state.is_running)
            Cg = st.number_input("Sosial (Cg)", value=1.5, step=0.1, disabled=st.session_state.is_running)
            pop_size, cx_rate, mut_prob = 100, 0.5, 0.15 
        else:
            pop_size = st.number_input("Populasi (Individu)", value=100, step=10, disabled=st.session_state.is_running)
            cx_rate = st.number_input("Crossover Rate", value=0.5, step=0.1, disabled=st.session_state.is_running)
            mut_prob = st.number_input("Mutation Prob", value=0.15, step=0.01, disabled=st.session_state.is_running)
            n_particle, W, Cp, Cg = 100, 0.7, 1.5, 1.5
            
    with col2:
        n_iter = st.number_input("Jumlah Iterasi", value=50, step=10, disabled=st.session_state.is_running)
        seed = st.number_input("Random Seed", value=42, step=1, disabled=st.session_state.is_running)

    st.divider()
    
    if not st.session_state.is_running:
        btn_start = st.button(f"🚀 Mulai Inversi ({st.session_state.method})", type="primary")
        btn_bootstrap = st.button("📊 Uji Ketidakpastian (30×)", type="secondary")
        btn_resolution = st.button("🧩 Cek Resolusi Data", type="secondary")
        btn_reset = st.button("🔄 Reset Aplikasi", type="secondary")
    else:
        st.info("⏳ Proses komputasi sedang berjalan...\nMohon tunggu, parameter dikunci.")
        btn_start, btn_bootstrap, btn_resolution, btn_reset = False, False, False, False

    if btn_reset:
        reset_app()

# ---------- Header Dinamis ----------
if st.session_state.method == "PSO":
    st.title("🌍 Inversi HVSR: Particle Swarm Optimization")
elif st.session_state.method == "GA":
    st.title("🌍 Inversi HVSR: Genetic Algorithm")

# ---------- Main Area ----------
col_plot1, col_plot2 = st.columns([2, 1])
with col_plot1:
    plot_hvsr_placeholder = st.empty()
with col_plot2:
    plot_error_placeholder = st.empty()
plot_vs_placeholder = st.empty()
plot_analysis_placeholder = st.empty()

# ---------- Eksekusi Inversi Utama ----------
if btn_start and st.session_state.freq is not None:
    vs_min = parse_list(vs_min_str)
    vs_max = parse_list(vs_max_str)
    h_min = parse_list(h_min_str)
    h_max = parse_list(h_max_str)
    qs = parse_list(qs_str)
    err_msg = validate_inputs(vs_min, vs_max, h_min, h_max, qs, n_layers, n_sed)

    if err_msg:
        st.error(err_msg)
    else:
        st.session_state.is_running = True
        with st.spinner(f"⏳ Menjalankan {st.session_state.method}... Mohon tunggu."):
            try:
                time.sleep(0.5) 
                scale_bounds = (float(st.session_state.scale_min), float(st.session_state.scale_max))
                
                if st.session_state.method == "PSO":
                    err, m_amp, m_vs, m_h, m_scale, err_curve = run_pso_inversion(
                        st.session_state.freq, st.session_state.amp,
                        vs_min, vs_max, h_min, h_max,
                        None, qs, n_particle, n_iter, W, Cp, Cg,
                        seed=seed, scale_bounds=scale_bounds,
                        allow_velocity_inversion=allow_v_inv,
                        vp_vs_ratio=vp_vs_ratio)
                else:
                    err, m_amp, m_vs, m_h, m_scale, err_curve = run_genetic_algorithm(
                        st.session_state.freq, st.session_state.amp,
                        vs_min, vs_max, h_min, h_max,
                        qs, pop_size, n_iter, cx_rate, mut_prob,
                        seed=seed, scale_bounds=scale_bounds,
                        allow_velocity_inversion=allow_v_inv,
                        vp_vs_ratio=vp_vs_ratio)

                st.session_state.results = {
                    'model_amp': m_amp, 'all_models': None,
                    'all_vs': None, 'all_h': None,
                    'vs': m_vs, 'thickness': m_h,
                    'scale': m_scale, 'error': err, 'err_curve': err_curve,
                    'method': st.session_state.method
                }
                
                # Simpan Gambar
                fig_h, ax_h = plt.subplots(figsize=(8, 4))
                fig_h.patch.set_facecolor('#0e1117')
                ax_h.set_facecolor('#0e1117')
                ax_h.plot(st.session_state.freq, st.session_state.amp, color='#00d2ff', linewidth=2, label='Data Observasi')
                ax_h.plot(st.session_state.freq, m_amp, color='#ff4757', linestyle='--', linewidth=2, label='Model Terbaik')
                ax_h.set_xscale('log')
                ax_h.set_xlabel('Frekuensi (Hz)', color='white')
                ax_h.set_ylabel('Amplitudo (H/V)', color='white')
                ax_h.set_title(f'Kurva HVSR ({st.session_state.method})', color='white', fontweight='bold')
                ax_h.tick_params(colors='white')
                ax_h.grid(True, which='both', linestyle=':', color='#444', alpha=0.7)
                leg = ax_h.legend(facecolor='#0e1117', edgecolor='#444')
                for t in leg.get_texts(): t.set_color("white")
                fig_h.tight_layout()
                st.session_state.fig_hvsr = fig_h

                fig_e, ax_e = plt.subplots(figsize=(4, 4))
                fig_e.patch.set_facecolor('#0e1117')
                ax_e.set_facecolor('#0e1117')
                ax_e.plot(err_curve, color='#a29bfe', linewidth=2)
                ax_e.set_xlabel('Iterasi', color='white')
                ax_e.set_ylabel('Error', color='white')
                ax_e.set_title('Kurva Pencarian', color='white', fontweight='bold')
                ax_e.tick_params(colors='white')
                ax_e.grid(True, linestyle=':', color='#444', alpha=0.7)
                fig_e.tight_layout()
                st.session_state.fig_err = fig_e

                h_sed = [h for h in m_h if not (isinstance(h, float) and np.isnan(h))]
                depth = np.cumsum(h_sed)
                top = [0] + list(depth[:-1])
                vs_sed = m_vs[:len(h_sed)]
                
                fig_v, ax_v = plt.subplots(figsize=(10, 3))
                fig_v.patch.set_facecolor('#0e1117')
                ax_v.set_facecolor('#0e1117')
                ax_v.step(vs_sed, top, where='post', color='#2ed573', linewidth=2, label='Profil Vs')
                ax_v.invert_yaxis()
                ax_v.set_xlabel('Kecepatan Vs (m/s)', color='white')
                ax_v.set_ylabel('Kedalaman (m)', color='white')
                ax_v.set_title('Model Lapisan Tanah (1D)', color='white', fontweight='bold')
                ax_v.tick_params(colors='white')
                ax_v.grid(True, linestyle=':', color='#444', alpha=0.7)
                leg_v = ax_v.legend(facecolor='#0e1117', edgecolor='#444')
                for t in leg_v.get_texts(): t.set_color("white")
                fig_v.tight_layout()
                st.session_state.fig_vs = fig_v
                
                # Simpan CSV
                df_res = pd.DataFrame({
                    "Lapisan": [f"Layer {i+1}" for i in range(len(m_vs))],
                    "Kecepatan Vs (m/s)": np.round(m_vs, 2),
                    "Ketebalan (m)": [f"{h:.2f}" if not np.isnan(h) else "Batuan Dasar" for h in m_h]
                })
                st.session_state.csv_data = df_res.to_csv(index=False).encode('utf-8')
                
                st.session_state.resolution = None
                st.session_state.bootstrap = None
                st.success(f"Inversi {st.session_state.method} Selesai!")
            except Exception as e:
                st.error(f"Terjadi kesalahan: {e}")
            finally:
                st.session_state.is_running = False

# ---------- Resolution Matrix ----------
if btn_resolution:
    if st.session_state.results is None:
        st.warning("⚠️ Anda harus menyelesaikan 'Mulai Inversi' terlebih dahulu.")
    else:
        with st.spinner("Menganalisis Matriks Resolusi..."):
            try:
                res = st.session_state.results
                h_sed = [h for h in res['thickness'] if not (isinstance(h, float) and np.isnan(h))]
                vs_min = parse_list(vs_min_str)
                vs_max = parse_list(vs_max_str)
                h_min = parse_list(h_min_str)
                h_max = parse_list(h_max_str)
                qs = parse_list(qs_str)
                
                R, names = compute_resolution_matrix(
                    res['vs'], h_sed, res['scale'],
                    st.session_state.freq, st.session_state.amp,
                    qs, vs_min, vs_max, h_min, h_max,
                    allow_v_inv, vp_vs_ratio)
                
                st.session_state.resolution = {'R': R, 'names': names}
                st.success("✅ Analisis Resolusi Selesai!")
            except Exception as e:
                st.error(f"Gagal menghitung resolusi: {e}")

# ---------- Bootstrap ----------
if btn_bootstrap and st.session_state.freq is not None:
    vs_min = parse_list(vs_min_str)
    vs_max = parse_list(vs_max_str)
    h_min = parse_list(h_min_str)
    h_max = parse_list(h_max_str)
    qs = parse_list(qs_str)
    err_msg = validate_inputs(vs_min, vs_max, h_min, h_max, qs, n_layers, n_sed)
    
    if err_msg:
        st.error(err_msg)
    else:
        st.session_state.is_running = True
        with st.spinner("Sedang menguji ketidakpastian (30x pencarian)..."):
            try:
                scale_bounds = (float(st.session_state.scale_min), float(st.session_state.scale_max))
                boot = run_bootstrap(
                    st.session_state.freq, st.session_state.amp,
                    vs_min, vs_max, h_min, h_max, qs,
                    n_particle, n_iter, W, Cp, Cg,
                    n_runs=30, scale_bounds=scale_bounds,
                    allow_velocity_inversion=allow_v_inv,
                    vp_vs_ratio=vp_vs_ratio, error_factor=1.5)
                
                st.session_state.bootstrap = boot
                st.session_state.results = {
                    'model_amp': boot['best']['model_amp'],
                    'vs': boot['best']['vs'],
                    'thickness': boot['best']['thickness'],
                    'scale': boot['best']['scale'],
                    'error': boot['best']['error'],
                    'err_curve': boot['best']['err_curve'],
                    'all_models': [r['model_amp'] for r in boot['accepted']],
                    'all_vs': [r['vs'] for r in boot['accepted']],
                    'all_h': [r['thickness'] for r in boot['accepted']],
                    'method': st.session_state.method
                }
                st.success(f"Selesai! {boot['n_accepted']} model valid.")
            except Exception as e:
                st.error(f"Gagal: {e}")
            finally:
                st.session_state.is_running = False

# ---------- Plotting & Ekspor ----------
if st.session_state.freq is not None:
    if st.session_state.fig_hvsr is not None:
        plot_hvsr_placeholder.pyplot(st.session_state.fig_hvsr)
    if st.session_state.fig_err is not None:
        plot_error_placeholder.pyplot(st.session_state.fig_err)
    if st.session_state.fig_vs is not None:
        plot_vs_placeholder.pyplot(st.session_state.fig_vs)

    if st.session_state.results:
        res = st.session_state.results
        
        st.subheader(f"📊 Hasil Inversi ({res.get('method', 'PSO')})")
        df_res = pd.DataFrame({
            "Lapisan": [f"Layer {i+1}" for i in range(len(res['vs']))],
            "Kecepatan Vs (m/s)": np.round(res['vs'], 2),
            "Ketebalan (m)": [
                f"{h:.2f}" if not np.isnan(h) else "Batuan Dasar (Half-Space)"
                for h in res['thickness']
            ],
        })
        st.table(df_res)
        
        st.info(f"**Algoritma:** {res.get('method', 'PSO')} | "
                f"**Faktor Skala:** {res['scale']:.2f} | "
                f"**Misfit Error:** {res['error']:.6f} | "
                f"**Vp/Vs:** {vp_vs_ratio:.2f}")

        st.write("---")
        st.subheader("💾 Unduh Hasil Inversi (Sekaligus)")
        
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
            if st.session_state.csv_data is not None:
                zip_file.writestr(f"hasil_inversi_{res.get('method', 'PSO')}.csv", st.session_state.csv_data)
            if st.session_state.fig_hvsr is not None:
                buf_hvsr = io.BytesIO()
                st.session_state.fig_hvsr.savefig(buf_hvsr, format="png", dpi=300, bbox_inches='tight', facecolor='#0e1117')
                zip_file.writestr(f"kurva_hvsr_{res.get('method', 'PSO')}.png", buf_hvsr.getvalue())
            if st.session_state.fig_vs is not None:
                buf_vs = io.BytesIO()
                st.session_state.fig_vs.savefig(buf_vs, format="png", dpi=300, bbox_inches='tight', facecolor='#0e1117')
                zip_file.writestr(f"profil_vs_{res.get('method', 'PSO')}.png", buf_vs.getvalue())

        st.download_button(
            label="📦 Unduh Semua Hasil (ZIP)",
            data=zip_buffer.getvalue(),
            file_name=f"hasil_inversi_{res.get('method', 'PSO')}.zip",
            mime="application/zip",
            use_container_width=True
        )
        
        st.caption("Klik tombol di atas untuk mengunduh Tabel (CSV) dan Gambar (PNG) sekaligus.")

        # ---- Analisis Tambahan ----
        with plot_analysis_placeholder.container():
            res_analysis = st.session_state.resolution
            boot = st.session_state.bootstrap

            if res_analysis or boot:
                tab1, tab2 = st.tabs(["🧩 Matriks Resolusi", "📊 Sebaran Posterior"])

                with tab1:
                    if res_analysis:
                        R = res_analysis['R']
                        names = res_analysis['names']
                        fig_R, ax_R = plt.subplots(figsize=(6, 5))
                        fig_R.patch.set_facecolor('#0e1117')
                        ax_R.set_facecolor('#0e1117')
                        im = ax_R.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
                        ax_R.set_xticks(range(len(names)))
                        ax_R.set_yticks(range(len(names)))
                        ax_R.set_xticklabels(names, rotation=45, ha='right', color='white', fontsize=8)
                        ax_R.set_yticklabels(names, color='white', fontsize=8)
                        ax_R.set_title('Matriks Resolusi', color='white', fontweight='bold', fontsize=10)
                        cbar = fig_R.colorbar(im, ax=ax_R)
                        cbar.ax.yaxis.set_tick_params(color='white')
                        cbar.ax.set_yticklabels([f"{v:.1f}" for v in cbar.get_ticks()], color='white', fontsize=8)
                        fig_R.tight_layout()
                        st.pyplot(fig_R)
                        st.caption("Diagonal terang (mendekati 1) = parameter akurat.")
                    else:
                        st.info("Klik '🧩 Cek Resolusi Data' untuk menganalisis.")

                with tab2:
                    if boot:
                        cols = st.columns(2)
                        with cols[0]:
                            fig_h, ax_h = plt.subplots(figsize=(5, 4))
                            fig_h.patch.set_facecolor('#0e1117')
                            ax_h.set_facecolor('#0e1117')
                            for i in range(n_layers):
                                ax_h.hist(boot['vs_samples'][:, i], bins=15,
                                          alpha=0.5, label=f"Vs {i+1}")
                            ax_h.set_xlabel('Kecepatan Vs (m/s)', color='white')
                            ax_h.set_ylabel('Frekuensi Muncul', color='white')
                            ax_h.set_title('Sebaran Nilai Vs', color='white', fontweight='bold', fontsize=10)
                            ax_h.tick_params(colors='white')
                            ax_h.grid(True, linestyle=':', color='#444', alpha=0.7)
                            leg = ax_h.legend(facecolor='#0e1117', edgecolor='#444', fontsize=8)
                            for t in leg.get_texts(): t.set_color("white")
                            fig_h.tight_layout()
                            st.pyplot(fig_h)
                        with cols[1]:
                            fig_s, ax_s = plt.subplots(figsize=(5, 4))
                            fig_s.patch.set_facecolor('#0e1117')
                            ax_s.set_facecolor('#0e1117')
                            ax_s.hist(boot['scale_samples'], bins=15,
                                      color='#a29bfe', alpha=0.7)
                            ax_s.set_xlabel('Faktor Skala', color='white')
                            ax_s.set_ylabel('Frekuensi Muncul', color='white')
                            ax_s.set_title('Sebaran Faktor Skala', color='white', fontweight='bold', fontsize=10)
                            ax_s.tick_params(colors='white')
                            ax_s.grid(True, linestyle=':', color='#444', alpha=0.7)
                            fig_s.tight_layout()
                            st.pyplot(fig_s)
                        st.caption(f"{boot['n_accepted']} model dianggap valid.")
                    else:
                        st.info("Klik '📊 Uji Ketidakpastian (30×)' untuk menganalisis.")