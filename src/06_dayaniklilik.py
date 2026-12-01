"""
06 - Dayanıklılık testi: görüntü bozulunca modeller hâlâ sahteyi yakalayabiliyor mu?

MANTIK
  Gerçek hayatta bir görüntü bize temiz gelmez: WhatsApp / Instagram onu JPEG ile
  sıkıştırır, kamera bulanıklaştırır, ekran görüntüsü gürültü ekler. Bir tespit modeli
  ancak bu bozulmalara dayanabiliyorsa işe yarar.
  Test setindeki görüntüleri kontrollü şekilde bozup her modelin doğruluğuna bakıyoruz:
    - JPEG sıkıştırma : kalite 90 -> 30   (yüksek frekansları siler!)
    - Bulanıklaştırma : Gauss, sigma 0.5 -> 1.5 (yine yüksek frekansları siler)
    - Gürültü         : Gauss, std 0.02 -> 0.10 (yüksek frekans EKLER)
  Beklenti: Frekans izlerine güvenen modeller JPEG ve bulanıklıkta daha çok etkilenebilir.

Modeller eğitilmez, sadece test edilir.

Çıktılar (outputs/dayaniklilik/):
  sonuclar.csv     -> her model x her bozulma için accuracy ve ROC-AUC
  dayaniklilik.png -> bozulma şiddetine göre doğruluk grafikleri

Kullanım (proje ana klasöründeyken):
    python src/06_dayaniklilik.py                 # sınıf başına 2000 test görüntüsü
    python src/06_dayaniklilik.py --n 500         # hızlı deneme
"""

import argparse
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import roc_auc_score

from data import PROJE, tensor_veri
from trainer import MODEL_KLASOR, cihaz_sec, model_yukle

VARSAYILAN_MODELLER = ["makale_en_iyi_uzun", "makale_en_iyi_boz", "frekans_tek",
                       "frekans_iki_kollu_uzun", "frekans_iki_kollu_boz",
                       "resnet18_ince", "efficientnet_b0_ince"]
KLASOR = PROJE / "outputs" / "dayaniklilik"

# (bozulma türü, şiddet listesi). Şiddet sırası: hafiften ağıra.
BOZULMALAR = [
    ("jpeg", [90, 70, 50, 30]),        # JPEG kalitesi (düştükçe sıkıştırma artar)
    ("bulaniklik", [0.5, 1.0, 1.5]),   # Gauss bulanıklığı sigma
    ("gurultu", [0.02, 0.05, 0.10]),   # Gauss gürültüsü standart sapma
]


def jpeg(x_uint8, kalite):
    """Her görüntüyü belirtilen kaliteyle JPEG'e kaydedip geri okur."""
    cikti = []
    for img in x_uint8:
        tampon = io.BytesIO()
        Image.fromarray(img.permute(1, 2, 0).numpy()).save(tampon, format="JPEG", quality=kalite)
        tampon.seek(0)
        cikti.append(torch.from_numpy(np.array(Image.open(tampon).convert("RGB"))).permute(2, 0, 1))
    return torch.stack(cikti).float() / 255.0


def boz(x_uint8, tur, siddet, g):
    """uint8 (N, 3, 32, 32) -> bozulmuş float [0, 1]"""
    x = x_uint8.float() / 255.0
    if tur == "temiz":
        return x
    if tur == "jpeg":
        return jpeg(x_uint8, siddet)
    if tur == "bulaniklik":
        return TF.gaussian_blur(x, kernel_size=5, sigma=siddet)
    if tur == "gurultu":
        return (x + torch.randn(x.shape, generator=g) * siddet).clamp(0, 1)
    raise ValueError(tur)


@torch.no_grad()
def degerlendir(model, x, y, cihaz, batch=256):
    olas = []
    for i in range(0, len(x), batch):
        olas.append(torch.sigmoid(model(x[i:i + batch].to(cihaz))).cpu())
    olas = torch.cat(olas).numpy()
    return float(((olas > 0.5) == y.numpy()).mean()), float(roc_auc_score(y.numpy(), olas))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeller", nargs="+", default=VARSAYILAN_MODELLER)
    p.add_argument("--n", type=int, default=2000, help="sınıf başına test görüntüsü")
    args = p.parse_args()

    KLASOR.mkdir(parents=True, exist_ok=True)
    cihaz = cihaz_sec()
    modeller = [m for m in args.modeller if (MODEL_KLASOR / f"{m}.pth").exists()]
    for m in set(args.modeller) - set(modeller):
        print(f"[atlandı] {m}: models/{m}.pth bulunamadı")

    # Dengeli bir test alt kümesi (aynı görüntüler her bozulmada ve her modelde kullanılır)
    d = tensor_veri()
    g = torch.Generator().manual_seed(1)
    secili = []
    for etiket in [0, 1]:
        idx = torch.nonzero(d["test_y"] == etiket).squeeze(1)
        secili.append(idx[torch.randperm(len(idx), generator=g)[: args.n]])
    secili = torch.cat(secili)
    x_u8, y = d["test_x"][secili], d["test_y"][secili]

    # Bozulmuş veri setlerini bir kez hazırla
    kosullar = [("temiz", 0)] + [(t, s) for t, liste in BOZULMALAR for s in liste]
    veri = {}
    for tur, siddet in kosullar:
        veri[(tur, siddet)] = boz(x_u8, tur, siddet, torch.Generator().manual_seed(1))
    print(f"{len(kosullar)} koşul x {len(y)} görüntü hazırlandı.")

    satirlar = []
    for ad in modeller:
        model = model_yukle(ad, cihaz)
        for (tur, siddet), x in veri.items():
            acc, auc = degerlendir(model, x, y, cihaz)
            satirlar.append({"model": ad, "kosul": f"{tur}_{siddet}", "bozulma": tur, "siddet": siddet,
                             "accuracy": acc, "roc_auc": auc})
        temiz = next(s["accuracy"] for s in satirlar if s["model"] == ad and s["bozulma"] == "temiz")
        print(f"{ad}: temiz doğruluk {temiz:.4f}")
        del model

    df = pd.DataFrame(satirlar)
    df.round(4).to_csv(KLASOR / "sonuclar.csv", index=False)

    # ---------- Grafik ----------
    eksen_adi = {"jpeg": "JPEG kalitesi (sağa doğru daha çok sıkıştırma)",
                 "bulaniklik": "Bulanıklık (sigma)", "gurultu": "Gürültü (std)"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for a, (tur, siddetler) in zip(ax, BOZULMALAR):
        etiketler = ["temiz"] + [str(s) for s in siddetler]
        for ad in modeller:
            m = df[df.model == ad]
            degerler = [m[m.bozulma == "temiz"].accuracy.iloc[0]] + \
                       [m[(m.bozulma == tur) & (m.siddet == s)].accuracy.iloc[0] for s in siddetler]
            a.plot(etiketler, degerler, "o-", label=ad, lw=2)
        a.axhline(0.5, color="gray", ls="--", lw=1)
        a.text(0, 0.505, "yazı tura (%50)", color="gray", fontsize=8)
        a.set(title=eksen_adi[tur], xlabel="şiddet")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Test doğruluğu")
    ax[0].legend(fontsize=8)
    plt.suptitle("Dayanıklılık: görüntü bozuldukça doğruluk nasıl değişiyor?")
    plt.tight_layout()
    plt.savefig(KLASOR / "dayaniklilik.png", dpi=150)
    plt.close()

    # ---------- Özet tablo ----------
    print("\n=== Doğruluk (%) ===")
    tablo = df.pivot(index="kosul", columns="model", values="accuracy")
    sira = [f"{t}_{s}" for t, s in kosullar]
    print((tablo.loc[sira][modeller] * 100).round(1).to_string())
    print(f"\nKaydedildi: {KLASOR}")


if __name__ == "__main__":
    main() 
    