import json
import time
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from metrics import AES_SBOX, compute_sac, compute_bic, evaluate_sbox

# 1. Aljabar GF(2^8): Polinomial Ireduksibel & Invers Multiplikatif
def poly_mod(a, b):
    """Sisa pembagian polinomial a mod b di GF(2)."""
    deg_b = b.bit_length() - 1
    while a.bit_length() - 1 >= deg_b:
        shift = (a.bit_length() - 1) - deg_b
        a ^= (b << shift)
    return a

def get_irreducible_polys_deg8():
    """Menemukan semua 30 polinomial ireduksibel derajat 8 di GF(2)."""
    irreducibles = []
    for p in range(0x101, 0x200, 2):  # derajat 8, suku konstanta = 1
        is_irred = True
        for d in range(2, 32):  # cek pembagi derajat 1..4
            if poly_mod(p, d) == 0:
                is_irred = False
                break
        if is_irred:
            irreducibles.append(p)
    return irreducibles

def gf_mul(a, b, poly):
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= (poly & 0xFF)
        b >>= 1
    return p

def build_inv_table(poly):
    """Tabel invers multiplikatif x^(-1) di GF(2^8) (0 -> 0)."""
    inv = np.zeros(256, dtype=np.uint8)
    for x in range(1, 256):
        # x^254 = x^(-1) di GF(2^8)
        res = 1
        base = x
        exp = 254
        while exp > 0:
            if exp & 1:
                res = gf_mul(res, base, poly)
            base = gf_mul(base, base, poly)
            exp >>= 1
        inv[x] = res
    return inv

# 2. Generator Matriks Afin 8x8 Invertible di GF(2)
def is_invertible_gf2(mat):
    """Cek apakah matriks biner 8x8 memiliki rank penuh (8) di GF(2)."""
    m = mat.copy()
    for col in range(8):
        pivot = -1
        for row in range(col, 8):
            if m[row, col] == 1:
                pivot = row
                break
        if pivot == -1:
            return False
        if pivot != col:
            m[[col, pivot]] = m[[pivot, col]]
        for row in range(8):
            if row != col and m[row, col] == 1:
                m[row] ^= m[col]
    return True

def random_invertible_matrix(rng):
    while True:
        mat = rng.integers(0, 2, size=(8, 8), dtype=np.uint8)
        if is_invertible_gf2(mat):
            return mat

def construct_sbox(inv_table, mat, constant=0x63):
    """Membangun S-box: S(x) = M * x^(-1) XOR c."""
    # Representasi biner dari inv_table (256 x 8)
    bits = ((inv_table[:, None] >> np.arange(8, dtype=np.uint8)) & 1)
    # Perkalian matriks di GF(2)
    transformed = (bits @ mat.T) % 2
    # Kembalikan ke integer 0..255 lalu XOR konstanta
    weights = (1 << np.arange(8, dtype=np.uint8))
    sbox = (transformed @ weights).astype(np.uint8) ^ np.uint8(constant)
    return sbox

def extract_features(poly_idx, mat):
    """Mengubah kandidat (polinomial + matriks 8x8) menjadi vektor fitur 65 dimensi."""
    return np.concatenate(([poly_idx], mat.flatten()))

# 3. Pipeline Utama: Surrogate Model Machine Learning
def main():
    start_time = time.time()
    rng = np.random.default_rng(42)

    polys = get_irreducible_polys_deg8()
    print(f"Ditemukan {len(polys)} polinomial ireduksibel derajat 8 di GF(2^8).")
    inv_tables = [build_inv_table(p) for p in polys]

    # --- STEP A: Generate Dataset Latih ---
    n_train = 600
    print(f"\n[1/3] Membentuk dataset latih ({n_train} kandidat S-box)...")
    X_train, y_train = [], []
    best_loss = float("inf")
    best_candidate = None

    for _ in range(n_train):
        p_idx = int(rng.integers(0, len(polys)))
        mat = random_invertible_matrix(rng)
        sbox = construct_sbox(inv_tables[p_idx], mat, constant=0x63)

        sac = compute_sac(sbox)
        _, bic_sac = compute_bic(sbox)
        loss = abs(sac - 0.5) + abs(bic_sac - 0.5)

        X_train.append(extract_features(p_idx, mat))
        y_train.append(loss)

        if loss < best_loss:
            best_loss = loss
            best_candidate = (p_idx, mat, sbox)

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    print(f"      Loss terbaik dari sampel acak awal: {best_loss:.6f}")

    # --- STEP B: Latih Model ML (Random Forest Surrogate) ---
    print("\n[2/3] Melatih Random Forest Surrogate Model...")
    model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print(f"      R^2 score pada data latih: {model.score(X_train, y_train):.4f}")

    # --- STEP C: Eksplorasi 10.000 Kandidat Baru dengan Panduan ML ---
    n_search = 10000
    top_k = 20
    print(f"\n[3/3] Menjelajahi {n_search} kandidat baru dengan prediksi ML...")
    candidates = []
    X_search = []

    for _ in range(n_search):
        p_idx = int(rng.integers(0, len(polys)))
        mat = random_invertible_matrix(rng)
        candidates.append((p_idx, mat))
        X_search.append(extract_features(p_idx, mat))

    preds = model.predict(np.array(X_search))
    top_indices = np.argsort(preds)[:top_k]

    print(f"      Mengevaluasi penuh {top_k} kandidat terbaik hasil saringan ML...")
    for idx in top_indices:
        p_idx, mat = candidates[idx]
        sbox = construct_sbox(inv_tables[p_idx], mat, constant=0x63)
        sac = compute_sac(sbox)
        _, bic_sac = compute_bic(sbox)
        loss = abs(sac - 0.5) + abs(bic_sac - 0.5)

        if loss < best_loss:
            best_loss = loss
            best_candidate = (p_idx, mat, sbox)

    # --- Evaluasi Akhir & Perbandingan dengan AES Asli ---
    best_p_idx, best_mat, best_sbox = best_candidate
    custom_metrics = evaluate_sbox(best_sbox)
    aes_metrics = evaluate_sbox(AES_SBOX)

    print("\n" + "=" * 55)
    print("PERBANDINGAN S-BOX CUSTOM (ML) VS S-BOX AES ASLI")
    print("=" * 55)
    print(f"{'Metrik':12s} | {'AES Asli':12s} | {'Custom (ML)':12s}")
    print("-" * 55)
    for k in aes_metrics:
        print(f"{k:12s} | {str(aes_metrics[k]):12s} | {str(custom_metrics[k]):12s}")
    print("=" * 55)
    print(f"Polinomial Terpilih : {hex(polys[best_p_idx])}")
    print(f"Total Waktu Proses  : {time.time() - start_time:.2f} detik")

    # Simpan ke best_sbox.json untuk dipakai AES & Streamlit
    output_data = {
        "sbox": best_sbox.tolist(),
        "polynomial_hex": hex(polys[best_p_idx]),
        "affine_matrix": best_mat.tolist(),
        "constant_hex": "0x63",
        "metrics_custom": custom_metrics,
        "metrics_aes": aes_metrics,
    }
    with open("best_sbox.json", "w") as f:
        json.dump(output_data, f, indent=2, default=lambda x: x.item())  # perbaikan di sini
    print("\nBerhasil disimpan ke 'best_sbox.json'!")

if __name__ == "__main__":
    main()