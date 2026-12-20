import numpy as np

# S-box AES standar sebagai acuan validasi
AES_SBOX = np.array([
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
], dtype=np.uint8)

# Precompute parity (jumlah bit 1 mod 2) untuk 0..255
PARITY = np.array([bin(i).count("1") % 2 for i in range(256)], dtype=np.int8)

def fwht(a):
    """Fast Walsh-Hadamard Transform untuk vektor panjang 256."""
    h = 1
    res = a.astype(np.int32).copy()
    while h < len(res):
        for i in range(0, len(res), h * 2):
            x = res[i:i + h].copy()
            y = res[i + h:i + 2 * h].copy()
            res[i:i + h] = x + y
            res[i + h:i + 2 * h] = x - y
        h *= 2
    return res

def is_bijective(sbox):
    sbox = np.asarray(sbox)
    return len(sbox) == 256 and len(np.unique(sbox)) == 256 and sbox.min() == 0 and sbox.max() == 255

def is_balanced(sbox):
    sbox = np.asarray(sbox, dtype=np.uint8)
    for bit in range(8):
        ones = np.sum((sbox >> bit) & 1)
        if ones != 128:
            return False
    return True

def compute_nl_and_lap(sbox):
    """Menghitung Nonlinearity (NL) dan Linear Approximation Probability (LAP)."""
    sbox = np.asarray(sbox, dtype=np.uint8)
    max_walsh_all = 0
    max_walsh_nonzero_a = 0

    for b in range(1, 256):
        # Kombinasi linear bit output: parity(b & S(x))
        f = PARITY[sbox & b].astype(np.int32)
        polar = 1 - 2 * f  # 0 -> +1, 1 -> -1
        w = np.abs(fwht(polar))
        max_walsh_all = max(max_walsh_all, int(np.max(w)))
        max_walsh_nonzero_a = max(max_walsh_nonzero_a, int(np.max(w[1:])))

    nl = 128 - (max_walsh_all // 2)
    lap = max_walsh_nonzero_a / 512.0
    return nl, lap

def compute_sac(sbox):
    """Menghitung Strict Avalanche Criterion (SAC)."""
    sbox = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint8)
    total = 0.0
    for i in range(8):
        diff = sbox ^ sbox[x ^ (1 << i)]
        for j in range(8):
            total += np.mean((diff >> j) & 1)
    return total / 64.0

def compute_bic(sbox):
    """Menghitung BIC-NL (minimum) dan BIC-SAC (rata-rata)."""
    sbox = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint8)
    min_bic_nl = 128
    sac_values = []

    for j in range(8):
        bit_j = (sbox >> j) & 1
        for k in range(j + 1, 8):
            bit_k = (sbox >> k) & 1
            f_jk = bit_j ^ bit_k

            # BIC-NL (sudah diperbaiki ke int32)
            polar = 1 - 2 * f_jk.astype(np.int32)
            w = np.abs(fwht(polar))
            nl_jk = 128 - (int(np.max(w)) // 2)
            if nl_jk < min_bic_nl:
                min_bic_nl = nl_jk

            # BIC-SAC
            for i in range(8):
                sac_values.append(np.mean(f_jk ^ f_jk[x ^ (1 << i)]))

    return min_bic_nl, float(np.mean(sac_values))

def compute_dap(sbox):
    """Menghitung Differential Approximation Probability (DAP)."""
    sbox = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint8)
    max_count = 0
    for dx in range(1, 256):
        dy = sbox ^ sbox[x ^ dx]
        counts = np.bincount(dy, minlength=256)
        max_count = max(max_count, int(np.max(counts)))
    return max_count / 256.0

def evaluate_sbox(sbox):
    """Mengembalikan dictionary lengkap semua metrik S-box."""
    nl, lap = compute_nl_and_lap(sbox)
    sac = compute_sac(sbox)
    bic_nl, bic_sac = compute_bic(sbox)
    dap = compute_dap(sbox)
    return {
        "Bijective": is_bijective(sbox),
        "Balanced": is_balanced(sbox),
        "NL": nl,
        "SAC": round(sac, 6),
        "BIC-NL": bic_nl,
        "BIC-SAC": round(bic_sac, 6),
        "LAP": round(lap, 6),
        "DAP": round(dap, 6),
    }

if __name__ == "__main__":
    print("=== Validasi Evaluator dengan S-box AES Asli ===")
    hasil = evaluate_sbox(AES_SBOX)
    for k, v in hasil.items():
        print(f"{k:10s}: {v}")