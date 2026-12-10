"""
07 - Gerçek dünya testi: modeller hiç görmediği görselleri tanıyabiliyor mu?

MANTIK
  Modellerimiz sadece CIFAKE ile eğitildi: gerçekler CIFAR-10'dan, sahteler sadece
  Stable Diffusion 1.4'ten. Peki telefonla çekilmiş bir fotoğraf ya da ChatGPT, Gemini,
  Midjourney gibi BAŞKA bir yapay zekânın ürettiği görsel gelince ne oluyor?
  Buna "genelleme" denir ve AI görsel tespitinin en büyük açık problemidir.
  Makalede bu deney yok: bizim katkımız.

KLASÖR YAPISI (görselleri sen koyacaksın)
  data/harici/
     REAL/      <- kendi telefonunla çektiğin fotoğraflar  (gerçek)
     chatgpt/   <- ChatGPT'ye ürettirdiğin görseller      (sahte)
     gemini/    <- Gemini'ye ürettirdiğin görseller        (sahte)
     ...        <- REAL dışındaki HER klasör "sahte" kabul edilir, istediğin kadar ekle
  Her görsel otomatik olarak ortadan kare kırpılıp 32x32'ye küçültülür (CIFAKE gibi).
  Desteklenen: .jpg .jpeg .png .webp (+ iPhone .heic için: pip install pillow-heif)

Çıktılar (outputs/harici/):
  sonuclar.csv  -> her klasör x her model için doğruluk
  ornekler.png  -> görseller ve en iyi modelin tahminleri

Kullanım (proje ana klasöründeyken):
    python src/07_harici_test.py
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from data import PROJE, VERI, goruntu_hazirla
from trainer import MODEL_KLASOR, cihaz_sec, model_yukle

try:  # iPhone fotoğrafları (.heic) için, kuruluysa
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC = True
except ImportError:
    HEIC = False

VARSAYILAN_MODELLER = ["makale_en_iyi_uzun", "makale_en_iyi_boz", "frekans_iki_kollu_boz",
                       "resnet18_ince", "efficientnet_b0_ince"]
UZANTILAR = {".jpg", ".jpeg", ".png", ".webp"} | ({".heic"} if HEIC else set())
KLASOR = PROJE / "outputs" / "harici"


def klasor_oku(klasor):
    """Bir klasördeki görselleri okuyup (N, 3, 32, 32) uint8 tensöre çevirir."""
    dosyalar = sorted(p for p in klasor.iterdir() if p.suffix.lower() in UZANTILAR)
    atlanan = [p.name for p in klasor.iterdir() if p.is_file() and p.suffix.lower() not in UZANTILAR
               and not p.name.startswith(".")]
    if atlanan:
        print(f"  [uyarı] {klasor.name}: {len(atlanan)} dosya okunamadı (format desteklenmiyor): {atlanan[:3]}")
    xs = []
    for p in dosyalar:
        with Image.open(p) as im:
            xs.append(goruntu_hazirla(ImageOps.exif_transpose(im)))  # telefon fotoğrafı yönünü düzelt
    if not xs:
        return None, []
    return torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous(), dosyalar


@torch.no_grad()
def real_olasiligi(model, x, cihaz):
    return torch.sigmoid(model(x.to(cihaz).float() / 255.0)).cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--klasor", default=str(VERI / "harici"))
    p.add_argument("--modeller", nargs="+", default=VARSAYILAN_MODELLER)
    args = p.parse_args()

    kok = Path(args.klasor)
    if not kok.exists():
        kok.mkdir(parents=True)
        (kok / "REAL").mkdir()
        raise SystemExit(f"{kok} klasörü oluşturuldu. İçine REAL/ ve sahte görseller için "
                         "klasörler (ör. chatgpt/) açıp görselleri koy, sonra tekrar çalıştır.")

    # ---------- Görselleri oku ----------
    gruplar = {}
    for alt in sorted(d for d in kok.iterdir() if d.is_dir()):
        x, dosyalar = klasor_oku(alt)
        if x is None:
            print(f"  [atlandı] {alt.name}: içinde görsel yok")
            continue
        gruplar[alt.name] = (x, dosyalar, 1 if alt.name.upper() == "REAL" else 0)
        print(f"{alt.name:12s}: {len(x)} görsel  ({'gerçek' if gruplar[alt.name][2] else 'sahte'})")
    if not gruplar:
        raise SystemExit("Hiç görsel bulunamadı.")

    KLASOR.mkdir(parents=True, exist_ok=True)
    cihaz = cihaz_sec()
    modeller = [m for m in args.modeller if (MODEL_KLASOR / f"{m}.pth").exists()]

    # ---------- Her model x her klasör ----------
    satirlar, olasiliklar = [], {}
    for ad in modeller:
        model = model_yukle(ad, cihaz)
        olasiliklar[ad] = {}
        for grup, (x, _, etiket) in gruplar.items():
            olas = real_olasiligi(model, x, cihaz)
            olasiliklar[ad][grup] = olas
            dogru = ((olas > 0.5).astype(int) == etiket).mean()
            satirlar.append({"model": ad, "klasor": grup, "n": len(x), "dogruluk": round(float(dogru), 4)})
        del model

    df = pd.DataFrame(satirlar)
    df.to_csv(KLASOR / "sonuclar.csv", index=False)
    tablo = df.pivot(index="klasor", columns="model", values="dogruluk")[modeller] * 100
    print("\n=== Doğruluk (%) | REAL satırı: gerçeğe 'gerçek' deme oranı, diğerleri: sahteye 'sahte' deme oranı ===")
    print(tablo.round(1).to_string())

    # Genel doğruluk: her görsel eşit ağırlıkta
    toplam = df.assign(d=df.dogruluk * df.n).groupby("model")[["d", "n"]].sum()
    genel = (toplam.d / toplam.n * 100)[modeller]
    print("\nGenel doğruluk (%):")
    for ad, v in genel.items():
        print(f"  {ad:24s} {v:.1f}")

    # ---------- Örnek görseller (genel doğruluğu en yüksek modelle) ----------
    en_iyi = genel.idxmax()
    k = 6
    fig, ax = plt.subplots(len(gruplar), k, figsize=(2 * k, 2.4 * len(gruplar)), squeeze=False)
    for i, (grup, (x, dosyalar, etiket)) in enumerate(gruplar.items()):
        for j in range(k):
            ax[i, j].axis("off")
            if j >= len(x):
                continue
            olas = float(olasiliklar[en_iyi][grup][j])
            tahmin = 1 if olas > 0.5 else 0
            with Image.open(dosyalar[j]) as im:
                ax[i, j].imshow(ImageOps.exif_transpose(im).convert("RGB"))
            ax[i, j].set_title(f"{'REAL' if tahmin else 'FAKE'} (%{100 * max(olas, 1 - olas):.0f})",
                               color="green" if tahmin == etiket else "red", fontsize=9)
        ax[i, 0].text(-0.1, 0.5, grup, transform=ax[i, 0].transAxes, ha="right", va="center", fontsize=10)
    plt.suptitle(f"Hiç görülmemiş görseller | model: {en_iyi}\n(yeşil = doğru, kırmızı = yanlış)", fontsize=11)
    plt.tight_layout()
    plt.savefig(KLASOR / "ornekler.png", dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\nKaydedildi: {KLASOR}")


if __name__ == "__main__":
    main()