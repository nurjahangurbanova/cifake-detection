"""
03 - Mimari arama: makalenin Tablo 2'sini yeniden üretme

Makale 12 farklı CNN yapısı denemiş:
    filtre sayısı  : 16, 32, 64, 128
    conv katmanı   : 1, 2, 3
    (dense katman yok, conv'lardan sonra doğrudan çıkış nöronu)
Biz de aynı 12 modeli eğitip sonuçları makaleyle karşılaştırıyoruz.

Kullanım (proje ana klasöründeyken):
    python src/03_mimari_arama.py                          # 12 modelin hepsi (~30-45 dk)
    python src/03_mimari_arama.py --epochs 1 --subset 0.05 # hızlı deneme (~1 dk)

Yarıda kalırsa tekrar çalıştır: daha önce eğitilmiş modeller atlanır.

Çıktılar:
    outputs/conv{F}x{K}/                      her modelin kendi sonuçları
    outputs/mimari_arama/tablo2.csv           bizim / makale / fark tablosu
    outputs/mimari_arama/tablo2_isi_haritasi.png   rapora koyulacak görsel

╔══════════════════════════════════════════════════════════════════╗
║  SENİN GÖREVİN: TODO A, B, C                                      ║
╚══════════════════════════════════════════════════════════════════╝
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from trainer import CIKTI_KLASOR, egit

FILTRELER = [16, 32, 64, 128]
KATMANLAR = [1, 2, 3]

# Makale Tablo 2: doğrulama doğruluğu (%)  ->  MAKALE[filtre][katman_indeksi]
MAKALE = {
    16: [90.06, 91.46, 91.63],
    32: [90.38, 92.93, 92.54],
    64: [90.94, 92.71, 92.38],
    128: [91.39, 92.98, 92.07],
}


def sonuc_al(ad, args):
    """
    Model daha önce TAM eğitilmişse kayıtlı sonucu okur, yoksa eğitir.
    Böylece script yarıda kalırsa baştan başlamak gerekmez.
    """
    yol = CIKTI_KLASOR / ad / "metrikler.json"
    if yol.exists() and args.subset == 1.0:
        kayit = json.loads(yol.read_text(encoding="utf-8"))
        if kayit.get("subset") == 1.0:
            print(f"[atlandı] {ad} zaten eğitilmiş: test acc {kayit['test']['accuracy']:.4f}")
            return kayit
    return egit(ad, epochs=args.epochs, subset=args.subset, grafik=False)


def isi_haritalari(bizim, makale, klasor):
    """Üç ısı haritası yan yana: makale, bizim, fark."""
    fark = bizim - makale
    fig, eksenler = plt.subplots(1, 3, figsize=(15, 4.2))
    basliklar = ["Makale (Tablo 2)", "Bizim sonuçlar (test)", "Fark (bizim − makale)"]
    for ax, veri, baslik in zip(eksenler, [makale, bizim, fark], basliklar):
        fark_mi = veri is fark
        sns.heatmap(
            veri, annot=True, fmt="+.2f" if fark_mi else ".2f", ax=ax,
            cmap="RdBu" if fark_mi else "Blues", center=0 if fark_mi else None,
            vmin=None if fark_mi else 89, vmax=None if fark_mi else 94,
            cbar_kws={"label": "puan" if fark_mi else "doğruluk (%)"},
            xticklabels=KATMANLAR, yticklabels=FILTRELER,
        )
        ax.set_title(baslik)
        ax.set_xlabel("Conv katman sayısı")
        ax.set_ylabel("Filtre sayısı")
    plt.tight_layout()
    plt.savefig(klasor / "tablo2_isi_haritasi.png", dpi=150)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--subset", type=float, default=1.0)
    args = p.parse_args()

        # Satırlar: filtre sayıları, sütunlar: katman sayıları
    bizim = pd.DataFrame(index=FILTRELER, columns=KATMANLAR, dtype=float)
    makale = pd.DataFrame(MAKALE, index=KATMANLAR).T  # aynı şekle getir
    bizim.index.name = makale.index.name = "filtre"

    for filtre in FILTRELER:
        for katman in KATMANLAR:
            ad = f"conv{filtre}x{katman}"                          # ör. "conv32x2"
            kayit = sonuc_al(ad, args)                             # eğit ya da kayıtlı sonucu oku
            bizim.loc[filtre, katman] = kayit["test"]["accuracy"] * 100  # oran -> yüzde

    fark = bizim - makale

    klasor = CIKTI_KLASOR / "mimari_arama"
    klasor.mkdir(parents=True, exist_ok=True)

    tablo = pd.concat({"bizim": bizim, "makale": makale, "fark": fark}, axis=1).round(2)
    tablo.to_csv(klasor / "tablo2.csv")

    print("\n=== TABLO 2: Test doğruluğu (%) | satır: filtre, sütun: conv katmanı ===")
    print("\nBizim:\n", bizim.round(2).to_string())
    print("\nMakale:\n", makale.to_string())
    print("\nFark (bizim - makale):\n", fark.round(2).to_string())
    print(f"\nOrtalama mutlak fark: {fark.abs().values.mean():.2f} puan")

    en_iyi = np.unravel_index(np.nanargmax(bizim.values), bizim.shape)
    print(f"Bizim en iyi: {FILTRELER[en_iyi[0]]} filtre x {KATMANLAR[en_iyi[1]]} katman "
          f"(%{bizim.values[en_iyi]:.2f}) | Makalenin en iyisi: 128 filtre x 2 katman (%92.98)")

    isi_haritalari(bizim.values.astype(float), makale.values.astype(float), klasor)
    print(f"\nKaydedildi: {klasor}")


if __name__ == "__main__":
    main()