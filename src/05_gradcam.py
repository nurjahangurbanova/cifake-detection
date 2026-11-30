"""
05 - Grad-CAM: model görüntünün NERESİNE bakarak karar veriyor?

MANTIK
  Bir CNN'in son konvolüsyon katmanı, görüntünün her bölgesi için "burada şu desen var"
  diyen özellik haritaları üretir. Grad-CAM şunu sorar:
    "Kararı (REAL ya da FAKE) değiştirmek için hangi özellik haritası ne kadar önemli?"
  1) İleri yayılım: son conv katmanının çıktısını (aktivasyonlar, A) kaydet.
  2) Geri yayılım: kararın skoru için o katmana gelen gradyanları (∂skor/∂A) kaydet.
  3) Her özellik haritasının önemi = gradyanlarının ortalaması (ağırlık, w).
  4) Isı haritası = ReLU( Σ w · A ): sadece karara OLUMLU katkı yapan bölgeler kalır.
  5) Haritayı görüntü boyutuna büyütüp üstüne bindir: kırmızı = kararda en etkili bölge.

Çıktılar (outputs/gradcam/):
  ornekler.png  -> aynı görüntüler üzerinde her modelin ısı haritası
  ortalama.png  -> her model için 1000 görüntünün ORTALAMA ısı haritası (REAL / FAKE ayrı)

Kullanım (proje ana klasöründeyken):
    python src/05_gradcam.py
    python src/05_gradcam.py --modeller makale_en_iyi_uzun resnet18_ince
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from data import PROJE, tensor_veri
from trainer import MODEL_KLASOR, cihaz_sec, model_yukle

VARSAYILAN_MODELLER = ["makale_en_iyi_uzun", "frekans_iki_kollu_uzun", "resnet18_ince", "efficientnet_b0_ince"]
KLASOR = PROJE / "outputs" / "gradcam"


class GradCAM:
    def __init__(self, model):
        self.model = model
        self.aktivasyon = None
        self.gradyan = None
        katman = model.gradcam_katmani()
        katman.register_forward_hook(self._ileri)

    def _ileri(self, modul, girdi, cikti):
        self.aktivasyon = cikti
        if cikti.requires_grad:  # geri yayılımda bu katmana gelen gradyanı yakala
            cikti.register_hook(lambda g: setattr(self, "gradyan", g))

    def __call__(self, x):
        """
        x: (N, 3, 32, 32) float [0, 1]
        Döndürür: ısı haritaları (N, 32, 32) [0, 1] ve REAL olasılıkları (N,)
        Her görüntü için modelin KENDİ kararı açıklanır:
          model REAL diyorsa skor = logit, FAKE diyorsa skor = -logit
        """
        self.model.zero_grad()
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)  # donmuş katmanlarda da gradyan aksın diye
            logit = self.model(x)
            yon = torch.where(logit > 0, 1.0, -1.0)
            (logit * yon).sum().backward()
        w = self.gradyan.mean(dim=(2, 3), keepdim=True)             # her haritanın önemi
        cam = F.relu((w * self.aktivasyon).sum(dim=1, keepdim=True))  # ağırlıklı toplam
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
        mx = cam.flatten(1).max(1).values.view(-1, 1, 1) + 1e-8
        return (cam / mx).detach().cpu(), torch.sigmoid(logit).detach().cpu()


def gorsel(x):
    return x.permute(1, 2, 0).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modeller", nargs="+", default=VARSAYILAN_MODELLER)
    p.add_argument("--ortalama_n", type=int, default=1000, help="ortalama harita için sınıf başına görüntü")
    args = p.parse_args()

    KLASOR.mkdir(parents=True, exist_ok=True)
    cihaz = cihaz_sec()
    modeller = [m for m in args.modeller if (MODEL_KLASOR / f"{m}.pth").exists()]
    for m in set(args.modeller) - set(modeller):
        print(f"[atlandı] {m}: models/{m}.pth bulunamadı")
    if not modeller:
        raise SystemExit("Hiç eğitilmiş model bulunamadı.")

    d = tensor_veri()
    x_test, y_test = d["test_x"].float() / 255.0, d["test_y"]
    g = torch.Generator().manual_seed(1)
    idx_real = torch.nonzero(y_test == 1).squeeze(1)
    idx_fake = torch.nonzero(y_test == 0).squeeze(1)
    idx_real = idx_real[torch.randperm(len(idx_real), generator=g)]
    idx_fake = idx_fake[torch.randperm(len(idx_fake), generator=g)]

    k = 4  # her sınıftan örnek sayısı
    ornek_idx = torch.cat([idx_real[:k], idx_fake[:k]])
    ornek_x = x_test[ornek_idx]

    camlar, olasiliklar, ortalamalar = {}, {}, {}
    for ad in modeller:
        model = model_yukle(ad, cihaz)
        gc = GradCAM(model)
        cam, olas = gc(ornek_x.to(cihaz))
        camlar[ad], olasiliklar[ad] = cam, olas

        ort = {}
        for sinif, idx in [("REAL", idx_real), ("FAKE", idx_fake)]:
            toplam = torch.zeros(32, 32)
            secili = idx[: args.ortalama_n]
            for i in range(0, len(secili), 100):
                c, _ = gc(x_test[secili[i:i + 100]].to(cihaz))
                toplam += c.sum(0)
            ort[sinif] = (toplam / len(secili)).numpy()
        ortalamalar[ad] = ort
        print(f"{ad}: Grad-CAM hesaplandı")
        del model, gc

    # ---------- 1) Örnek görüntüler ----------
    satir = 1 + len(modeller)
    fig, ax = plt.subplots(satir, 2 * k, figsize=(2 * 2 * k, 2.3 * satir))
    for j in range(2 * k):
        gercek_sinif = "REAL" if j < k else "FAKE"
        ax[0, j].imshow(gorsel(ornek_x[j]))
        ax[0, j].set_title(f"Gerçek sınıf: {gercek_sinif}", fontsize=9)
        for i, ad in enumerate(modeller, start=1):
            olas = float(olasiliklar[ad][j])
            tahmin = "REAL" if olas > 0.5 else "FAKE"
            renk = "green" if tahmin == gercek_sinif else "red"
            ax[i, j].imshow(gorsel(ornek_x[j]))
            ax[i, j].imshow(camlar[ad][j], cmap="jet", alpha=0.5)
            ax[i, j].set_title(f"{tahmin} ({max(olas, 1 - olas):.0%})", fontsize=9, color=renk)
    for i, ad in enumerate(["Görüntü"] + modeller):
        ax[i, 0].set_ylabel(ad, fontsize=9, rotation=0, ha="right", va="center")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    plt.suptitle("Grad-CAM: kırmızı bölgeler modelin kararında en etkili yerler\n"
                 "(yeşil başlık = doğru tahmin, kırmızı = yanlış)", fontsize=11)
    plt.tight_layout()
    plt.savefig(KLASOR / "ornekler.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---------- 2) Ortalama ısı haritaları ----------
    fig, ax = plt.subplots(len(modeller), 2, figsize=(5, 2.4 * len(modeller)), squeeze=False)
    for i, ad in enumerate(modeller):
        for j, sinif in enumerate(["REAL", "FAKE"]):
            im = ax[i, j].imshow(ortalamalar[ad][sinif], cmap="jet", vmin=0, vmax=1)
            ax[i, j].set_title(f"{ad}\n{sinif} ortalaması", fontsize=8)
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.03)
    plt.suptitle(f"Ortalama Grad-CAM ({args.ortalama_n} görüntü / sınıf)\n"
                 "Model ortalamada görüntünün neresine bakıyor?", fontsize=10)
    plt.savefig(KLASOR / "ortalama.png", dpi=150, bbox_inches="tight")
    plt.close()

    print("\nOrtalama ısı: merkez (orta 16x16) / kenar oranı  (>1 = model ortaya, <1 = kenarlara bakıyor)")
    maske = np.zeros((32, 32), bool)
    maske[8:24, 8:24] = True
    for ad in modeller:
        for sinif in ["REAL", "FAKE"]:
            h = ortalamalar[ad][sinif]
            print(f"  {ad:26s} {sinif}: {h[maske].mean() / (h[~maske].mean() + 1e-8):.2f}")
    print(f"Kaydedildi: {KLASOR}")


if __name__ == "__main__":
    main()