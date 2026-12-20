import io
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from aes_custom import build_inv_sbox, derive_key_128, evaluate_image_encryption
from metrics import AES_SBOX

st.set_page_config(
    page_title="Konstruksi S-box ML & Enkripsi Citra AES",
    page_icon="🔐",
    layout="wide",
)


@st.cache_data
def load_sbox_data(path="best_sbox.json"):
    with open(path, "r") as f:
        return json.load(f)


def make_sample_image(size=256):
    """Membuat citra uji sintetis RGB jika user belum mengunggah gambar."""
    x = np.linspace(0, 255, size, dtype=np.uint8)
    r = np.tile(x, (size, 1))
    g = np.tile(x[:, None], (1, size))
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    q1, q2 = size // 4, (3 * size) // 4
    b[q1:q2, q1:q2] = 210
    r[q1 + 20:q2 - 20, q1 + 20:q2 - 20] = 40
    return Image.fromarray(np.stack([r, g, b], axis=2), mode="RGB")


def sbox_to_dataframe(sbox, fmt="Hex"):
    grid = np.asarray(sbox, dtype=np.uint8).reshape(16, 16)
    headers = [f"{i:X}" for i in range(16)]
    if fmt == "Hex":
        data = [[f"{val:02X}" for val in row] for row in grid]
    else:
        data = grid.astype(int)
    return pd.DataFrame(data, index=headers, columns=headers)


def array_to_png_bytes(img_array):
    buf = io.BytesIO()
    Image.fromarray(img_array, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def plot_histograms(orig_img, enc_img):
    """Plot histogram RGB citra asli vs citra terenkripsi."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    channels = [(0, "red", "Red"), (1, "green", "Green"), (2, "blue", "Blue")]

    for ax, img, title in [
        (axes[0], orig_img, "Histogram Citra Asli"),
        (axes[1], enc_img, "Histogram Citra Terenkripsi"),
    ]:
        for ch, color, label in channels:
            counts = np.bincount(img[:, :, ch].ravel(), minlength=256)
            ax.plot(range(256), counts, color=color, alpha=0.8, linewidth=1.2, label=label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Intensitas Piksel (0–255)")
        ax.set_ylabel("Frekuensi")
        ax.set_xlim(0, 255)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend()

    plt.tight_layout()
    return fig


# --- Load Data S-box Hasil ML ---
data = load_sbox_data()
sbox_custom = np.array(data["sbox"], dtype=np.uint8)
inv_sbox_custom = build_inv_sbox(sbox_custom)
m_custom = data["metrics_custom"]
m_aes = data["metrics_aes"]

st.title("🔐 Konstruksi S-box 8-bit Berbasis Machine Learning & Enkripsi Citra AES")
st.caption(
    "Optimasi S-box pada GF(2^8) menggunakan Random Forest Surrogate Model "
    "serta implementasi enkripsi citra AES-128 mode CBC dan CTR."
)

tab1, tab2, tab3 = st.tabs([
    "1. Analisis & Perbandingan S-box",
    "2. Enkripsi & Dekripsi Citra",
    "3. Evaluasi Citra & Histogram",
])

# ==============================================================================
# TAB 1: ANALISIS & PERBANDINGAN S-BOX
# ==============================================================================
with tab1:
    st.subheader("Ringkasan Metrik S-box Custom (ML)")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("NL", m_custom["NL"], delta=f"{m_custom['NL'] - m_aes['NL']} vs AES")
    c2.metric("SAC", f"{m_custom['SAC']:.6f}", delta=f"{abs(m_custom['SAC']-0.5) - abs(m_aes['SAC']-0.5):.6f} err", delta_color="inverse")
    c3.metric("BIC-NL", m_custom["BIC-NL"], delta=f"{m_custom['BIC-NL'] - m_aes['BIC-NL']} vs AES")
    c4.metric("BIC-SAC", f"{m_custom['BIC-SAC']:.6f}", delta=f"{abs(m_custom['BIC-SAC']-0.5) - abs(m_aes['BIC-SAC']-0.5):.6f} err", delta_color="inverse")
    c5.metric("LAP", f"{m_custom['LAP']:.4f}", delta="Ideal (0.0625)", delta_color="off")
    c6.metric("DAP", f"{m_custom['DAP']:.6f}", delta="Ideal (0.015625)", delta_color="off")

    st.markdown("---")
    col_comp, col_param = st.columns([3, 2])

    with col_comp:
        st.subheader("Perbandingan S-box Custom (ML) vs S-box AES Asli")
        comp_df = pd.DataFrame({
            "Kriteria": ["Bijective", "Balanced", "NL", "SAC", "BIC-NL", "BIC-SAC", "LAP", "DAP"],
            "Target Ideal": ["True", "True", "112", "0.5", "112", "0.5", "0.0625", "0.015625"],
            "AES Asli": [str(m_aes[k]) for k in ["Bijective", "Balanced", "NL", "SAC", "BIC-NL", "BIC-SAC", "LAP", "DAP"]],
            "Custom S-box (ML)": [str(m_custom[k]) for k in ["Bijective", "Balanced", "NL", "SAC", "BIC-NL", "BIC-SAC", "LAP", "DAP"]],
        })
        st.dataframe(comp_df, hide_index=True)

    with col_param:
        st.subheader("Parameter Konstruksi Aljabar")
        st.write(f"- **Polinomial Ireduksibel GF(2^8):** `{data['polynomial_hex']}`")
        st.write(f"- **Konstanta Afin:** `{data['constant_hex']}`")
        st.write("- **Matriks Afin 8×8 Invertible (hasil optimasi ML):**")
        mat_df = pd.DataFrame(data["affine_matrix"], columns=[f"c{i}" for i in range(8)])
        st.dataframe(mat_df, hide_index=True)

    st.markdown("---")
    fmt = st.radio("Format tampilan tabel S-box:", ["Hex", "Desimal"], horizontal=True)
    col_sb, col_isb = st.columns(2)
    with col_sb:
        st.subheader("Tabel S-box Custom (16×16)")
        st.dataframe(sbox_to_dataframe(sbox_custom, fmt=fmt))
    with col_isb:
        st.subheader("Tabel Inverse S-box Custom (16×16)")
        st.dataframe(sbox_to_dataframe(inv_sbox_custom, fmt=fmt))

# ==============================================================================
# TAB 2: ENKRIPSI & DEKRIPSI CITRA
# ==============================================================================
with tab2:
    st.subheader("Pengaturan Enkripsi Citra AES-128")
    col_in1, col_in2, col_in3 = st.columns(3)

    with col_in1:
        uploaded = st.file_uploader("Upload Citra (PNG / JPG)", type=["png", "jpg", "jpeg"])
        max_dim = st.selectbox(
            "Ukuran maks citra (untuk kecepatan proses)",
            options=[256, 384, 512, "Asli (tanpa resize)"],
            index=0,
        )

    with col_in2:
        mode = st.selectbox("Mode Operasi AES (Non-ECB)", ["CBC", "CTR"])
        sbox_choice = st.selectbox("Pilih S-box", ["Custom S-box (ML)", "AES Asli"])

    with col_in3:
        password = st.text_input("Kunci Rahasia (Password)", value="uas-kriptografi-2026", type="password")
        run_btn = st.button("🚀 Enkripsi & Dekripsi Citra", type="primary")

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        img_source = uploaded.name
    else:
        pil_img = make_sample_image(256)
        img_source = "Citra Uji Bawaan (256×256)"

    if max_dim != "Asli (tanpa resize)":
        pil_img.thumbnail((int(max_dim), int(max_dim)))

    img_array = np.array(pil_img, dtype=np.uint8)
    st.info(f"Sumber citra aktif: **{img_source}** | Resolusi diproses: **{img_array.shape[1]}×{img_array.shape[0]} px** (RGB)")

    if run_btn:
        if not password:
            st.error("Kunci rahasia tidak boleh kosong.")
        else:
            selected_sbox = sbox_custom if sbox_choice == "Custom S-box (ML)" else AES_SBOX
            key = derive_key_128(password)
            with st.spinner(f"Menjalankan enkripsi & dekripsi AES-128 mode {mode}..."):
                result = evaluate_image_encryption(img_array, key, selected_sbox, mode=mode)

            st.session_state["last_result"] = {
                "orig_img": img_array,
                "mode": mode,
                "sbox_choice": sbox_choice,
                "img_source": img_source,
                **result,
            }

    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        st.success(
            f"Selesai dalam **{res['elapsed_sec']} detik** ({res['sbox_choice']} | Mode **{res['mode']}**) — "
            f"Dekripsi Identik 100%: **{res['exact_match']}**"
        )
        st.code(f"IV / Nonce (Hex): {res['iv'].hex()}", language="text")

        c_orig, c_enc, c_dec = st.columns(3)
        with c_orig:
            st.image(res["orig_img"], caption="Citra Asli")
        with c_enc:
            st.image(res["enc_img"], caption=f"Citra Terenkripsi (AES-{res['mode']})")
            st.download_button(
                "⬇️ Unduh Citra Terenkripsi",
                data=array_to_png_bytes(res["enc_img"]),
                file_name=f"encrypted_{res['mode'].lower()}.png",
                mime="image/png",
            )
        with c_dec:
            st.image(res["dec_img"], caption="Citra Terdekripsi")
            st.download_button(
                "⬇️ Unduh Citra Terdekripsi",
                data=array_to_png_bytes(res["dec_img"]),
                file_name=f"decrypted_{res['mode'].lower()}.png",
                mime="image/png",
            )

# ==============================================================================
# TAB 3: EVALUASI KEAMANAN CITRA & HISTOGRAM
# ==============================================================================
with tab3:
    st.subheader("Analisis Keamanan Hasil Enkripsi Citra")

    if "last_result" not in st.session_state:
        st.warning("Jalankan proses enkripsi terlebih dahulu di **Tab 2** untuk melihat hasil analisis Entropi, NPCR, UACI, dan Histogram.")
    else:
        res = st.session_state["last_result"]
        st.caption(f"Hasil untuk **{res['img_source']}** menggunakan **{res['sbox_choice']}** (Mode **{res['mode']}**)")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Entropi Citra Asli", f"{res['entropy_orig']:.6f}")
        m2.metric("Entropi Terenkripsi", f"{res['entropy_enc']:.6f}", delta="Target: ~8.0", delta_color="off")
        m3.metric("NPCR", f"{res['npcr']:.4f}%", delta="Target: ~99.6%", delta_color="off")
        m4.metric("UACI", f"{res['uaci']:.4f}%", delta="Target: ~33.46%", delta_color="off")

        eval_df = pd.DataFrame({
            "Metrik": ["Entropi Citra Terenkripsi", "NPCR", "UACI", "Integritas Dekripsi"],
            "Hasil Uji": [f"{res['entropy_enc']:.6f}", f"{res['npcr']:.4f}%", f"{res['uaci']:.4f}%", "Identik 100%" if res["exact_match"] else "Tidak Cocok"],
            "Target Ideal": ["Mendekati 8.0", "Mendekati 99.6%", "Mendekati 33.46%", "Identik 100%"],
        })
        st.dataframe(eval_df, hide_index=True)

        st.markdown("---")
        st.subheader("Perbandingan Histogram RGB (Asli vs Terenkripsi)")
        fig = plot_histograms(res["orig_img"], res["enc_img"])
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Histogram citra terenkripsi yang rata/seragam menunjukkan distribusi intensitas piksel "
            "telah teracak merata sehingga tahan terhadap analisis statistik."
        )