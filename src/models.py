"""
Modeller: Bird & Lotfi (2024) makalesindeki CNN.

Girdi : (N, 3, 32, 32) RGB görüntüler, [0, 1] aralığında
Çıktı : (N,) ham skor (logit) -> pozitif = REAL, negatif = FAKE

Makaleden: ReLU aktivasyon, tek çıkış nöronu + sigmoid, binary cross-entropy
Bizim varsayımımız (makalede yok): 3x3 kernel, her conv'dan sonra 2x2 MaxPool
"""

import re

import torch
import torch.nn as nn


class CifakeCNN(nn.Module):
    def __init__(self, filtre=32, conv_katman=2, dense=(64,)):
        """
        filtre      : her conv katmanındaki filtre sayısı (makalede 16, 32, 64, 128 denenmiş)
        conv_katman : kaç conv katmanı üst üste konacak (makalede 1, 2, 3)
        dense       : conv'lardan sonraki dense katmanların nöron sayıları, ör. (64,) ya da ()
        """
        super().__init__()

        # ---------- 1. kısım: ÖZELLİK ÇIKARICI (features) ----------
        katmanlar = []
        giris = 3  # ilk katmana giren kanal sayısı: R, G, B
        for _ in range(conv_katman):
            # TODO 1: conv bloğu -> Conv2d (3x3) + ReLU + MaxPool (2x2)
            katmanlar += [nn.Conv2d(giris, filtre, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2)]
            giris = filtre
        self.features = nn.Sequential(*katmanlar)

        # Flatten'dan sonra kaç sayı çıkacağını sahte bir görüntüyle ölçüyoruz
        with torch.no_grad():
            n = self.features(torch.zeros(1, 3, 32, 32)).numel()

        # ---------- 2. kısım: SINIFLANDIRICI (classifier) ----------
        kafa = [nn.Flatten()]
        onceki = n
        for d in dense:
            # TODO 2: dense katman + ReLU
            kafa += [nn.Linear(onceki, d), nn.ReLU()]
            onceki = d

        # TODO 3: çıkış katmanı, tek nöron (sigmoid kayıp fonksiyonunun içinde)
        kafa.append(nn.Linear(onceki, 1))

        self.classifier = nn.Sequential(*kafa)

    def forward(self, x):
        # TODO 4: önce features, sonra classifier; (N, 1) -> (N,)
        return self.classifier(self.features(x)).squeeze(1)

    def gradcam_katmani(self):
        """Aşama 4'te Grad-CAM için kullanacağız: son conv katmanı."""
        return [m for m in self.features if isinstance(m, nn.Conv2d)][-1]
# ---------------------------------------------------------------- Model listesi
MODELLER = {
    "makale_en_iyi": lambda: CifakeCNN(32, 2, (64,)),   # Makale Tablo 7: %93.55
    "makale_conv128": lambda: CifakeCNN(128, 2, ()),    # Makale özeti: %92.98
}

# Makalede raporlanan doğrulama sonuçları (karşılaştırma için)
MAKALE_SONUCLARI = {
    "makale_en_iyi": {"accuracy": 0.9355, "precision": 0.925, "recall": 0.948, "f1": 0.936},
    "makale_conv128": {"accuracy": 0.9298},
}


def model_olustur(ad):
    """
    ad: 'makale_en_iyi', 'makale_conv128' veya 'conv64x3' gibi
        ('conv{F}x{K}' = F filtreli, K conv katmanlı, dense'siz model -> 03_mimari_arama.py kullanacak)
    """
    m = re.fullmatch(r"conv(\d+)x(\d+)", ad)
    if m:
        return CifakeCNN(int(m[1]), int(m[2]), ())
    if ad not in MODELLER:
        raise ValueError(f"Bilinmeyen model: {ad}. Seçenekler: {list(MODELLER)} veya conv32x2 gibi")
    return MODELLER[ad]()


# ---------------------------------------------------------------- Kendini kontrol et
if __name__ == "__main__":
    for ad, beklenen in [("makale_en_iyi", 84_001), ("makale_conv128", 155_777)]:
        model = model_olustur(ad)
        cikti = model(torch.rand(4, 3, 32, 32))  # 4 tane rastgele "görüntü"
        n = sum(p.numel() for p in model.parameters())
        dogru = n == beklenen and tuple(cikti.shape) == (4,)
        print(f"\n{ad}: çıkış şekli {tuple(cikti.shape)}, parametre sayısı {n:,}  "
              + ("✅" if dogru else f"❌  (beklenen: (4,) ve {beklenen:,})"))
        print(model)