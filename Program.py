GARIS = "=" * 62

# ---------- KASUS 1: SKRINING TBC ----------
def teorema_bayes(prior, sensitivitas, fpr):
    evidence = sensitivitas * prior + fpr * (1 - prior)
    posterior = sensitivitas * prior / evidence
    return evidence, posterior

def confusion_matrix(total, prior, sensitivitas, fpr):
    sakit = round(total * prior)
    sehat = total - sakit
    tp = round(sakit * sensitivitas)
    fn = sakit - tp
    fp = round(sehat * fpr)
    tn = sehat - fp
    return tp, fn, fp, tn

def hitung_metrik(tp, fn, fp, tn):
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {
        "Accuracy": (tp + tn) / (tp + fn + fp + tn),
        "Precision": precision,
        "Recall": recall,
        "Specificity": tn / (tn + fp),
        "NPV": tn / (tn + fn),
        "F1-Score": 2 * precision * recall / (precision + recall),
    }

def kasus_tbc(lokasi, total, prior, sensitivitas, fpr):
    evidence, posterior = teorema_bayes(prior, sensitivitas, fpr)
    tp, fn, fp, tn = confusion_matrix(total, prior, sensitivitas, fpr)

    print(f"\n[{lokasi}] prevalensi = {prior:.0%}, total = {total} pasien")
    print(f"{'':<14}{'Prediksi +':>12}{'Prediksi -':>12}{'Total':>8}")
    print(f"{'Aktual Sakit':<14}{tp:>12}{fn:>12}{tp + fn:>8}")
    print(f"{'Aktual Sehat':<14}{fp:>12}{tn:>12}{fp + tn:>8}")
    print(f"{'Total':<14}{tp + fp:>12}{fn + tn:>12}{total:>8}")
    print(f"{'P(+)':<12}: {evidence:.4f}")
    print(f"{'P(S|+)':<12}: {posterior:.2%}")
    for nama, nilai in hitung_metrik(tp, fn, fp, tn).items():
        print(f"{nama:<12}: {nilai:.2%}")

# ---------- KASUS 2: TIFUS VS INFEKSI VIRUS ----------
JUMLAH = {"Tifus": 60, "Infeksi Virus": 140}
GEJALA_YA = {
    "Demam Sore-Malam": {"Tifus": 48, "Infeksi Virus": 28},
    "Lidah Kotor": {"Tifus": 42, "Infeksi Virus": 14},
    "Mual/Nyeri Perut": {"Tifus": 36, "Infeksi Virus": 70},
}

def naive_bayes(pasien):
    total = sum(JUMLAH.values())
    skor = {}
    for kelas, jumlah in JUMLAH.items():
        nilai = jumlah / total                       # prior
        for gejala, jawaban in pasien.items():
            p_ya = GEJALA_YA[gejala][kelas] / jumlah
            nilai *= p_ya if jawaban == "Ya" else 1 - p_ya
        skor[kelas] = nilai
    evidence = sum(skor.values())
    posterior = {kelas: s / evidence for kelas, s in skor.items()}
    return skor, evidence, posterior

def diagnosis(nama, pasien):
    skor, evidence, posterior = naive_bayes(pasien)
    print(f"\n[{nama}]")
    for gejala, jawaban in pasien.items():
        print(f"  {gejala:<18}= {jawaban}")
    for kelas in JUMLAH:
        print(f"{'Skor ' + kelas:<24}: {skor[kelas]:.4f}")
    print(f"{'Evidence P(X)':<24}: {evidence:.4f}")
    for kelas in JUMLAH:
        print(f"{'Posterior ' + kelas:<24}: {posterior[kelas]:.2%}")
    print(f'Kesimpulan diagnosis    : "{max(posterior, key=posterior.get)}"')

# ---------- PROGRAM UTAMA ----------
print(GARIS)
print("KASUS 1 - SKRINING TBC DAN CONFUSION MATRIX")
print(GARIS)
kasus_tbc("Klinik Umum", 2000, 0.05, 0.90, 0.10)
kasus_tbc("Daerah Endemis", 2000, 0.25, 0.90, 0.10)

print()
print(GARIS)
print("KASUS 2 - NAIVE BAYES: TIFUS VS INFEKSI VIRUS")
print(GARIS)
diagnosis("Pasien A", {
    "Demam Sore-Malam": "Ya", "Lidah Kotor": "Tidak", "Mual/Nyeri Perut": "Ya",
})
diagnosis("Pasien B", {
    "Demam Sore-Malam": "Ya", "Lidah Kotor": "Ya", "Mual/Nyeri Perut": "Tidak",
})
