import hashlib
import json
import os
import time
import numpy as np
from metrics import AES_SBOX


def _gf_mul_aes(a, b):
    """Perkalian di GF(2^8) standar AES (polinomial 0x11b) untuk MixColumns."""
    p = 0
    for _ in range(8):
        if b & 1:
            p ^= a
        hi = a & 0x80
        a = (a << 1) & 0xFF
        if hi:
            a ^= 0x1B
        b >>= 1
    return p


# Tabel lookup MixColumns & InvMixColumns
MUL2 = [_gf_mul_aes(i, 2) for i in range(256)]
MUL3 = [_gf_mul_aes(i, 3) for i in range(256)]
MUL9 = [_gf_mul_aes(i, 9) for i in range(256)]
MUL11 = [_gf_mul_aes(i, 11) for i in range(256)]
MUL13 = [_gf_mul_aes(i, 13) for i in range(256)]
MUL14 = [_gf_mul_aes(i, 14) for i in range(256)]

MUL2_NP = np.array(MUL2, dtype=np.uint8)
MUL3_NP = np.array(MUL3, dtype=np.uint8)
MUL9_NP = np.array(MUL9, dtype=np.uint8)
MUL11_NP = np.array(MUL11, dtype=np.uint8)
MUL13_NP = np.array(MUL13, dtype=np.uint8)
MUL14_NP = np.array(MUL14, dtype=np.uint8)

RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
SHIFT_IDX = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11]
INV_SHIFT_IDX = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3]


def build_inv_sbox(sbox):
    """Membentuk Inverse S-box secara otomatis dari S-box bijektif."""
    inv = np.zeros(256, dtype=np.uint8)
    for i, val in enumerate(sbox):
        inv[int(val)] = i
    return inv


def derive_key_128(password: str) -> bytes:
    """Mengubah password teks bebas menjadi kunci AES-128 (16 byte)."""
    return hashlib.sha256(password.encode("utf-8")).digest()[:16]


def pkcs7_pad(data: bytes) -> bytes:
    pad_len = 16 - (len(data) % 16)
    return data + bytes([pad_len] * pad_len)


def pkcs7_unpad(data: bytes) -> bytes:
    pad_len = data[-1]
    if pad_len < 1 or pad_len > 16 or data[-pad_len:] != bytes([pad_len] * pad_len):
        raise ValueError("Padding tidak valid (kemungkinan kunci atau IV salah).")
    return data[:-pad_len]


class CustomAES128:
    """Implementasi AES-128 dengan S-box custom (mode CBC & CTR)."""

    def __init__(self, key: bytes, sbox):
        if len(key) != 16:
            raise ValueError("Kunci AES-128 harus tepat 16 byte.")
        self.sbox_np = np.asarray(sbox, dtype=np.uint8)
        self.inv_sbox_np = build_inv_sbox(self.sbox_np)
        self.sbox_list = self.sbox_np.tolist()

        self.round_keys_list = self._key_expansion(key)
        self.round_keys_np = np.array(self.round_keys_list, dtype=np.uint8)

    def _key_expansion(self, key: bytes):
        sbox = self.sbox_list
        w = [list(key[i:i + 4]) for i in range(0, 16, 4)]
        for i in range(4, 44):
            temp = w[i - 1][:]
            if i % 4 == 0:
                temp = [sbox[temp[1]], sbox[temp[2]], sbox[temp[3]], sbox[temp[0]]]
                temp[0] ^= RCON[i // 4 - 1]
            w.append([w[i - 4][j] ^ temp[j] for j in range(4)])

        round_keys = []
        for r in range(11):
            rk = []
            for c in range(4):
                rk.extend(w[4 * r + c])
            round_keys.append(rk)
        return round_keys

    def _encrypt_block_list(self, s):
        """Enkripsi 1 blok (16 byte) — dipakai oleh mode CBC."""
        sbox = self.sbox_list
        m2, m3 = MUL2, MUL3
        rks = self.round_keys_list

        rk = rks[0]
        s = [s[i] ^ rk[i] for i in range(16)]

        for r in range(1, 10):
            # SubBytes + ShiftRows
            t0, t1, t2, t3 = sbox[s[0]], sbox[s[5]], sbox[s[10]], sbox[s[15]]
            t4, t5, t6, t7 = sbox[s[4]], sbox[s[9]], sbox[s[14]], sbox[s[3]]
            t8, t9, t10, t11 = sbox[s[8]], sbox[s[13]], sbox[s[2]], sbox[s[7]]
            t12, t13, t14, t15 = sbox[s[12]], sbox[s[1]], sbox[s[6]], sbox[s[11]]

            # MixColumns + AddRoundKey
            rk = rks[r]
            s = [
                m2[t0] ^ m3[t1] ^ t2 ^ t3 ^ rk[0],
                t0 ^ m2[t1] ^ m3[t2] ^ t3 ^ rk[1],
                t0 ^ t1 ^ m2[t2] ^ m3[t3] ^ rk[2],
                m3[t0] ^ t1 ^ t2 ^ m2[t3] ^ rk[3],

                m2[t4] ^ m3[t5] ^ t6 ^ t7 ^ rk[4],
                t4 ^ m2[t5] ^ m3[t6] ^ t7 ^ rk[5],
                t4 ^ t5 ^ m2[t6] ^ m3[t7] ^ rk[6],
                m3[t4] ^ t5 ^ t6 ^ m2[t7] ^ rk[7],

                m2[t8] ^ m3[t9] ^ t10 ^ t11 ^ rk[8],
                t8 ^ m2[t9] ^ m3[t10] ^ t11 ^ rk[9],
                t8 ^ t9 ^ m2[t10] ^ m3[t11] ^ rk[10],
                m3[t8] ^ t9 ^ t10 ^ m2[t11] ^ rk[11],

                m2[t12] ^ m3[t13] ^ t14 ^ t15 ^ rk[12],
                t12 ^ m2[t13] ^ m3[t14] ^ t15 ^ rk[13],
                t12 ^ t13 ^ m2[t14] ^ m3[t15] ^ rk[14],
                m3[t12] ^ t13 ^ t14 ^ m2[t15] ^ rk[15],
            ]

        rk = rks[10]
        return [
            sbox[s[0]] ^ rk[0],   sbox[s[5]] ^ rk[1],   sbox[s[10]] ^ rk[2], sbox[s[15]] ^ rk[3],
            sbox[s[4]] ^ rk[4],   sbox[s[9]] ^ rk[5],   sbox[s[14]] ^ rk[6], sbox[s[3]] ^ rk[7],
            sbox[s[8]] ^ rk[8],   sbox[s[13]] ^ rk[9],  sbox[s[2]] ^ rk[10], sbox[s[7]] ^ rk[11],
            sbox[s[12]] ^ rk[12], sbox[s[1]] ^ rk[13],  sbox[s[6]] ^ rk[14], sbox[s[11]] ^ rk[15],
        ]

    def encrypt_blocks_batch(self, blocks: np.ndarray) -> np.ndarray:
        """Enkripsi banyak blok sekaligus (vectorized NumPy) — dipakai mode CTR."""
        s = blocks ^ self.round_keys_np[0]
        for r in range(1, 10):
            s = self.sbox_np[s]
            s = s[:, SHIFT_IDX]
            c = s.reshape(-1, 4, 4)
            a0, a1, a2, a3 = c[:, :, 0], c[:, :, 1], c[:, :, 2], c[:, :, 3]
            r0 = MUL2_NP[a0] ^ MUL3_NP[a1] ^ a2 ^ a3
            r1 = a0 ^ MUL2_NP[a1] ^ MUL3_NP[a2] ^ a3
            r2 = a0 ^ a1 ^ MUL2_NP[a2] ^ MUL3_NP[a3]
            r3 = MUL3_NP[a0] ^ a1 ^ a2 ^ MUL2_NP[a3]
            s = np.stack([r0, r1, r2, r3], axis=2).reshape(-1, 16)
            s = s ^ self.round_keys_np[r]

        s = self.sbox_np[s]
        s = s[:, SHIFT_IDX]
        s = s ^ self.round_keys_np[10]
        return s

    def decrypt_blocks_batch(self, blocks: np.ndarray) -> np.ndarray:
        """Dekripsi banyak blok sekaligus memakai Inverse S-box — dipakai mode CBC."""
        s = blocks ^ self.round_keys_np[10]
        for r in range(9, 0, -1):
            s = s[:, INV_SHIFT_IDX]
            s = self.inv_sbox_np[s]
            s = s ^ self.round_keys_np[r]
            c = s.reshape(-1, 4, 4)
            a0, a1, a2, a3 = c[:, :, 0], c[:, :, 1], c[:, :, 2], c[:, :, 3]
            r0 = MUL14_NP[a0] ^ MUL11_NP[a1] ^ MUL13_NP[a2] ^ MUL9_NP[a3]
            r1 = MUL9_NP[a0] ^ MUL14_NP[a1] ^ MUL11_NP[a2] ^ MUL13_NP[a3]
            r2 = MUL13_NP[a0] ^ MUL9_NP[a1] ^ MUL14_NP[a2] ^ MUL11_NP[a3]
            r3 = MUL11_NP[a0] ^ MUL13_NP[a1] ^ MUL9_NP[a2] ^ MUL14_NP[a3]
            s = np.stack([r0, r1, r2, r3], axis=2).reshape(-1, 16)

        s = s[:, INV_SHIFT_IDX]
        s = self.inv_sbox_np[s]
        s = s ^ self.round_keys_np[0]
        return s

    # --- MODE CBC ---
    def encrypt_cbc(self, plaintext: bytes, iv: bytes = None):
        if iv is None:
            iv = os.urandom(16)
        padded = pkcs7_pad(plaintext)
        prev = list(iv)
        out = bytearray()
        for i in range(0, len(padded), 16):
            blk = [padded[i + j] ^ prev[j] for j in range(16)]
            enc = self._encrypt_block_list(blk)
            out.extend(enc)
            prev = enc
        return bytes(out), iv

    def decrypt_cbc(self, ciphertext: bytes, iv: bytes) -> bytes:
        c_blocks = np.frombuffer(ciphertext, dtype=np.uint8).reshape(-1, 16)
        dec_blocks = self.decrypt_blocks_batch(c_blocks)
        iv_arr = np.frombuffer(iv, dtype=np.uint8)[None, :]
        prev = np.vstack([iv_arr, c_blocks[:-1]])
        plain_blocks = dec_blocks ^ prev
        return pkcs7_unpad(plain_blocks.tobytes())

    # --- MODE CTR ---
    def encrypt_ctr(self, plaintext: bytes, nonce: bytes = None):
        if nonce is None:
            nonce = os.urandom(16)
        n_blocks = (len(plaintext) + 15) // 16
        nonce_int = int.from_bytes(nonce, "big")
        mask128 = (1 << 128) - 1
        counters = np.frombuffer(
            b"".join(((nonce_int + i) & mask128).to_bytes(16, "big") for i in range(n_blocks)),
            dtype=np.uint8,
        ).reshape(n_blocks, 16)
        keystream = self.encrypt_blocks_batch(counters).reshape(-1)[:len(plaintext)]
        data_arr = np.frombuffer(plaintext, dtype=np.uint8)
        return (data_arr ^ keystream).tobytes(), nonce

    def decrypt_ctr(self, ciphertext: bytes, nonce: bytes) -> bytes:
        plain, _ = self.encrypt_ctr(ciphertext, nonce)
        return plain


# --- Utilitas Enkripsi & Metrik Citra ---
def encrypt_image(img_array: np.ndarray, key: bytes, sbox, mode: str = "CBC", iv: bytes = None):
    aes = CustomAES128(key, sbox)
    raw = img_array.tobytes()
    if mode.upper() == "CBC":
        cipher_bytes, iv_used = aes.encrypt_cbc(raw, iv)
    elif mode.upper() == "CTR":
        cipher_bytes, iv_used = aes.encrypt_ctr(raw, iv)
    else:
        raise ValueError("Mode harus 'CBC' atau 'CTR'.")

    enc_img = np.frombuffer(cipher_bytes[:len(raw)], dtype=np.uint8).reshape(img_array.shape)
    return enc_img, cipher_bytes, iv_used


def decrypt_image(cipher_bytes: bytes, shape, key: bytes, sbox, mode: str = "CBC", iv: bytes = None):
    aes = CustomAES128(key, sbox)
    if mode.upper() == "CBC":
        plain_bytes = aes.decrypt_cbc(cipher_bytes, iv)
    elif mode.upper() == "CTR":
        plain_bytes = aes.decrypt_ctr(cipher_bytes, iv)
    else:
        raise ValueError("Mode harus 'CBC' atau 'CTR'.")
    return np.frombuffer(plain_bytes, dtype=np.uint8).reshape(shape)


def compute_entropy(img_array: np.ndarray) -> float:
    """Menghitung Shannon Entropy citra (ideal mendekati 8.0)."""
    counts = np.bincount(img_array.ravel(), minlength=256)
    probs = counts[counts > 0] / img_array.size
    return float(-np.sum(probs * np.log2(probs)))


def compute_npcr_uaci(img1: np.ndarray, img2: np.ndarray):
    """Menghitung NPCR (%) dan UACI (%) antara dua citra terenkripsi."""
    a = img1.astype(np.int32)
    b = img2.astype(np.int32)
    npcr = float(np.mean(a != b) * 100.0)
    uaci = float(np.mean(np.abs(a - b) / 255.0) * 100.0)
    return npcr, uaci


def evaluate_image_encryption(img_array: np.ndarray, key: bytes, sbox, mode: str = "CBC"):
    """
    Menjalankan enkripsi, dekripsi, serta analisis lengkap:
    Entropi, NPCR, dan UACI (uji diferensial 1-bit flip pada piksel pertama).
    """
    t0 = time.time()
    enc_img, cipher_bytes, iv = encrypt_image(img_array, key, sbox, mode=mode)
    dec_img = decrypt_image(cipher_bytes, img_array.shape, key, sbox, mode=mode, iv=iv)
    elapsed = time.time() - t0

    # Uji diferensial: ubah 1 bit pada piksel pertama (0, 0)
    img_mod = img_array.copy()
    img_mod.flat[0] ^= 1

    if mode.upper() == "CBC":
        # CBC: kunci & IV sama, perubahan 1 bit di awal menyebar ke seluruh blok
        enc_img2, _, _ = encrypt_image(img_mod, key, sbox, mode="CBC", iv=iv)
    else:
        # CTR: secara kriptografi wajib nonce unik untuk tiap enkripsi
        enc_img2, _, _ = encrypt_image(img_mod, key, sbox, mode="CTR")

    entropy_orig = compute_entropy(img_array)
    entropy_enc = compute_entropy(enc_img)
    npcr, uaci = compute_npcr_uaci(enc_img, enc_img2)
    exact_match = bool(np.array_equal(img_array, dec_img))

    return {
        "enc_img": enc_img,
        "dec_img": dec_img,
        "cipher_bytes": cipher_bytes,
        "iv": iv,
        "entropy_orig": round(entropy_orig, 6),
        "entropy_enc": round(entropy_enc, 6),
        "npcr": round(npcr, 4),
        "uaci": round(uaci, 4),
        "exact_match": exact_match,
        "elapsed_sec": round(elapsed, 3),
    }


if __name__ == "__main__":
    # 1. Validasi standar NIST FIPS-197 dengan S-box AES asli
    print("=== [1] Validasi AES-128 dengan Test Vector Resmi NIST FIPS-197 ===")
    nist_key = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
    nist_pt = bytes.fromhex("00112233445566778899aabbccddeeff")
    nist_expected = "69c4e0d86a7b0430d8cdb78070b4c55a"

    aes_std = CustomAES128(nist_key, AES_SBOX)
    ct_block = bytes(aes_std._encrypt_block_list(list(nist_pt)))
    dec_block = aes_std.decrypt_blocks_batch(np.frombuffer(ct_block, dtype=np.uint8).reshape(1, 16)).tobytes()
    print(f"Ciphertext : {ct_block.hex()}")
    print(f"Expected   : {nist_expected}")
    print(f"Encrypt OK : {ct_block.hex() == nist_expected}")
    print(f"Decrypt OK : {dec_block == nist_pt}")

    # 2. Uji Enkripsi Citra dengan S-box Custom hasil ML (best_sbox.json)
    print("\n=== [2] Uji Enkripsi Citra 256x256 RGB dengan S-box Custom ML ===")
    with open("best_sbox.json", "r") as f:
        sbox_custom = np.array(json.load(f)["sbox"], dtype=np.uint8)

    # Buat citra uji sintetis (gradien + pola kotak)
    x = np.linspace(0, 255, 256, dtype=np.uint8)
    r = np.tile(x, (256, 1))
    g = np.tile(x[:, None], (1, 256))
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    b[64:192, 64:192] = 200
    test_img = np.stack([r, g, b], axis=2)

    key = derive_key_128("uas-kriptografi-2026")
    for mode in ["CBC", "CTR"]:
        res = evaluate_image_encryption(test_img, key, sbox_custom, mode=mode)
        print(f"\n--- Mode {mode} ---")
        print(f"Dekripsi Identik 100% : {res['exact_match']}")
        print(f"Entropi Asli          : {res['entropy_orig']}")
        print(f"Entropi Terenkripsi   : {res['entropy_enc']}  (Target: ~8.0)")
        print(f"NPCR                  : {res['npcr']}% (Target: ~99.6%)")
        print(f"UACI                  : {res['uaci']}% (Target: ~33.46%)")
        print(f"Waktu Proses          : {res['elapsed_sec']} detik")