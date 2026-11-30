"""
04 - Frekans analizi: gerçek ve AI üretimi görüntülerin Fourier spektrumları farklı mı?

MANTIK
  Fourier dönüşümü bir görüntüyü "hangi sıklıkta tekrar eden desenlerden oluşuyor"
  diye ayrıştırır:
    - spektrumun MERKEZİ  = düşük frekans  -> genel şekil, yumuşak renk geçişleri
    - spektrumun KENARLARI = yüksek frekans -> ince detay, keskin kenarlar, gürültü
  Diffusion modelleri görüntüyü üretirken ve büyütürken (upsampling) yüksek frekanslarda
  kendine özgü izler bırakır. Tek bir görüntüde bu iz gözle görülmez, ama binlerce
  görüntünün ORTALAMA spektrumu alınınca fark ortaya çıkar.

Bu script eğitim yapmaz, sadece veriyi analiz eder (~1 dakika).

Çıktılar (outputs/frekans/):
  ornek_spektrumlar.png -> birkaç görüntü ve tek tek spektrumları
  spektrum.png          -> ortalama spektrum: gerçek | sahte | fark
  radyal.png            -> merkezden uzaklığa göre ortalama enerji (1 boyutlu profil)
  frekans_ozet.json     -> rapora girecek sayılar

Kullanım (proje ana klasöründeyken):
    python src/04_frekans_spektrum.py
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import PROJE, tensor_veri

N = 5000  # her sınıftan kaç görüntünün ortalaması alınacak
KLASOR = PROJE / "outputs" / "frekans"


def log_spektrum(img_uint8):
    """(N, 3, 32, 32) uint8 -> (N, 32, 32) log genlik spektrumu (merkez = düşük frekans)."""
    img = img_uint8.float() / 255.0
    gri = 0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]
    f = torch.fft.fftshift(torch.fft.fft2(gri), dim=(-2, -1))
    return torch.log1p(f.abs())


def radyal_profil(s):
    """
    2 boyutlu spektrumu 1 boyuta indirir: merkezden aynı uzaklıktaki (aynı frekanstaki)
    tüm noktaların ortalaması. x ekseni = frekans, y ekseni = o frekanstaki ortalama enerji.
    """
    h, w = s.shape
    yy, xx = np.indices((h, w))
    r = np.sqrt((xx - w // 2) ** 2 + (yy - h // 2) ** 2).astype(int)
    return np.bincount(r.ravel(), s.ravel()) / np.bincount(r.ravel())


def main():
    KLASOR.mkdir(parents=True, exist_ok=True)
    d = tensor_veri()
    x, y = d["train_x"], d["train_y"]
    g = torch.Generator().manual_seed(1)

    def ornekle(etiket, n):
        idx = torch.nonzero(y == etiket).squeeze(1)
        return x[idx[torch.randperm(len(idx), generator=g)[:n]]]

    gercek_img, sahte_img = ornekle(1, N), ornekle(0, N)  # REAL = 1, FAKE = 0
    gercek = log_spektrum(gercek_img).mean(0).numpy()
    sahte = log_spektrum(sahte_img).mean(0).numpy()
    fark = sahte - gercek

    # ---------- 1) Örnek görüntüler ve tek tek spektrumları ----------
    k = 4
    fig, ax = plt.subplots(4, k, figsize=(2.2 * k, 9))
    for i in range(k):
        for satir, (img, ad) in enumerate([(gercek_img, "REAL"), (sahte_img, "FAKE")]):
            ax[2 * satir, i].imshow(img[i].permute(1, 2, 0).numpy())
            ax[2 * satir + 1, i].imshow(log_spektrum(img[i:i + 1])[0].numpy(), cmap="magma")
            ax[2 * satir, i].set_title(ad, fontsize=9)
    for a in ax.ravel():
        a.axis("off")
    plt.suptitle("Görüntüler ve Fourier spektrumları\n(tek bir görüntüde fark görebiliyor musun?)", fontsize=11)
    plt.tight_layout()
    plt.savefig(KLASOR / "ornek_spektrumlar.png", dpi=150)
    plt.close()

    # ---------- 2) Ortalama spektrumlar ve fark ----------
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, veri, baslik in [(ax[0], gercek, f"Gerçek (REAL) ortalama spektrum\n{N} görüntü"),
                            (ax[1], sahte, f"AI üretimi (FAKE) ortalama spektrum\n{N} görüntü")]:
        im = a.imshow(veri, cmap="magma")
        a.set_title(baslik, fontsize=10)
        a.axis("off")
        plt.colorbar(im, ax=a, fraction=0.046)
    s = np.abs(fark).max()
    im = ax[2].imshow(fark, cmap="coolwarm", vmin=-s, vmax=s)
    ax[2].set_title("Fark (FAKE − REAL)\nkırmızı: AI'da daha fazla enerji, mavi: daha az", fontsize=10)
    ax[2].axis("off")
    plt.colorbar(im, ax=ax[2], fraction=0.046)
    plt.tight_layout()
    plt.savefig(KLASOR / "spektrum.png", dpi=150)
    plt.close()

    # ---------- 3) Radyal profil ----------
    rg, rs = radyal_profil(gercek), radyal_profil(sahte)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(rg, "o-", label="Gerçek (REAL)", lw=2, ms=3)
    a1.plot(rs, "o-", label="AI üretimi (FAKE)", lw=2, ms=3)
    a1.set(xlabel="Frekans (merkezden uzaklık)  →  yüksek frekans",
           ylabel="Ortalama log genlik", title="Radyal frekans profili")
    a1.legend()
    a1.grid(alpha=0.3)
    a2.bar(range(len(rs)), rs - rg, color=["tab:red" if v > 0 else "tab:blue" for v in rs - rg])
    a2.axhline(0, color="k", lw=0.8)
    a2.set(xlabel="Frekans (merkezden uzaklık)  →  yüksek frekans",
           ylabel="FAKE − REAL", title="Her frekanstaki fark")
    a2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(KLASOR / "radyal.png", dpi=150)
    plt.close()

    # ---------- 4) Özet sayılar ----------
    ucte = len(rg) // 3
    ozet = {
        "goruntu_sayisi_sinif_basina": N,
        "dusuk_frekans_enerji (ilk 1/3)": {"gercek": round(float(rg[:ucte].mean()), 4),
                                            "sahte": round(float(rs[:ucte].mean()), 4)},
        "orta_frekans_enerji (orta 1/3)": {"gercek": round(float(rg[ucte:2 * ucte].mean()), 4),
                                            "sahte": round(float(rs[ucte:2 * ucte].mean()), 4)},
        "yuksek_frekans_enerji (son 1/3)": {"gercek": round(float(rg[2 * ucte:].mean()), 4),
                                             "sahte": round(float(rs[2 * ucte:].mean()), 4)},
        "en_buyuk_fark_frekansi": int(np.argmax(np.abs(rs - rg))),
        "radyal_gercek": [round(float(v), 4) for v in rg],
        "radyal_sahte": [round(float(v), 4) for v in rs],
    }
    (KLASOR / "frekans_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Ortalama log genlik (REAL vs FAKE) ===")
    for anahtar in ["dusuk_frekans_enerji (ilk 1/3)", "orta_frekans_enerji (orta 1/3)",
                    "yuksek_frekans_enerji (son 1/3)"]:
        v = ozet[anahtar]
        print(f"{anahtar:34s} gerçek {v['gercek']:.3f} | sahte {v['sahte']:.3f} | "
              f"fark {v['sahte'] - v['gercek']:+.3f}")
    print(f"En büyük farkın olduğu frekans (merkezden uzaklık): {ozet['en_buyuk_fark_frekansi']}")
    print(f"Kaydedildi: {KLASOR}")


if __name__ == "__main__":
    main()