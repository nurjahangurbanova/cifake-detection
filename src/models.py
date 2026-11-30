"""
Projedeki modeller.

Girdi : (N, 3, 32, 32) RGB görüntüler, [0, 1] aralığında
Çıktı : (N,) ham skor (logit) -> pozitif = REAL, negatif = FAKE

1) CifakeCNN        -> Bird & Lotfi (2024) makalesindeki CNN (Aşama 1)
2) OnEgitimliModel  -> Transfer öğrenme: ImageNet'te eğitilmiş ResNet-18 / EfficientNet-B0 (Aşama 2)
3) FrekansCNN       -> BİZİM KATKIMIZ: RGB + Fourier spektrumu, iki kollu model (Aşama 3)

Makaleden: ReLU aktivasyon, tek çıkış nöronu + sigmoid, binary cross-entropy
Bizim varsayımımız (makalede yok): 3x3 kernel, her conv'dan sonra 2x2 MaxPool
"""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm


# ===================================================================== 1) Makale CNN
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
            # TODO 1 ✅ Conv bloğu: Conv2d (3x3) -> ReLU -> MaxPool (2x2)
            #   Conv2d  : görüntüde 3x3'lük filtreler gezdirip kenar/doku gibi desenleri bulur.
            #             "giris" kanal alır, "filtre" kadar kanal (özellik haritası) çıkarır.
            #   ReLU    : negatif değerleri sıfırlar -> model doğrusal olmayan ilişkileri öğrenebilir.
            #   MaxPool : her 2x2 bölgeden en büyük değeri alır -> boyut yarıya iner.
            #   giris = filtre : bir sonraki conv'a giren kanal sayısı artık bu katmanın çıkışı.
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
            # TODO 2 ✅ Dense (tam bağlantılı) katman + ReLU
            #   Linear(onceki, d): gelen her sayı d nöronun her birine bağlanır (w·x + b).
            #   onceki = d : bir sonraki katman bu katmanın çıkışını giriş olarak alır.
            kafa += [nn.Linear(onceki, d), nn.ReLU()]
            onceki = d

        # TODO 3 ✅ Çıkış katmanı: TEK nöron
        #   İkili sınıflandırma (REAL/FAKE) için tek bir skor yeter: pozitif = REAL, negatif = FAKE.
        #   Sigmoid burada YOK: trainer.py'deki BCEWithLogitsLoss sigmoid'i kendi içinde uygular
        #   (sayısal olarak daha kararlı). Burada da ekleseydik sigmoid iki kez uygulanırdı.
        kafa.append(nn.Linear(onceki, 1))

        self.classifier = nn.Sequential(*kafa)

    def forward(self, x):
        # TODO 4 ✅ İleri yayılım: önce özellik çıkarıcı, sonra sınıflandırıcı
        #   .squeeze(1): çıktı şekli (N, 1) -> (N,), çünkü etiketler de (N,) şeklinde.
        return self.classifier(self.features(x)).squeeze(1)

    def gradcam_katmani(self):
        """Aşama 4'te Grad-CAM için kullanacağız: son conv katmanı."""
        return [m for m in self.features if isinstance(m, nn.Conv2d)][-1]


# ============================================================ 2) Transfer öğrenme
# ImageNet görüntüleri bu ortalama ve standart sapmayla normalize edilmişti.
# Önceden eğitilmiş ağ, girdisini aynı ölçekte görmeyi bekliyor.
IMAGENET_ORT = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# 32x32 görüntüleri bu boyuta büyütüyoruz. ImageNet modelleri 224x224 ile eğitildi,
# ama 224 bizim için ~3 kat daha yavaş olur. 128 hız ve başarı arasında bir denge.
GIRIS_BOYUTU = 128


class OnEgitimliModel(nn.Module):
    """
    ImageNet'te (1.2 milyon fotoğraf, 1000 sınıf) önceden eğitilmiş bir ağ.
    İki strateji:
      dondur=True  -> ÖZELLİK ÇIKARICI: ağın tamamı sabit, sadece yeni son katman eğitilir
      dondur=False -> İNCE AYAR (fine-tuning): ağın tamamı küçük adımlarla yeniden eğitilir
    """

    def __init__(self, ad, dondur=False, pretrained=True):
        super().__init__()
        self.ad = ad

        if ad == "efficientnet_b0":
            agirlik = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            self.net = tvm.efficientnet_b0(weights=agirlik)
            # ÖRNEK: Orijinal son katman 1000 sınıf (ImageNet) çıkarıyor.
            # Onu, aynı sayıda giriş alıp 1 çıkış veren yeni bir katmanla değiştiriyoruz.
            self.net.classifier[-1] = nn.Linear(self.net.classifier[-1].in_features, 1)
            son_katman = self.net.classifier[-1]

        elif ad == "resnet18":
            agirlik = tvm.ResNet18_Weights.DEFAULT if pretrained else None
            self.net = tvm.resnet18(weights=agirlik)
            # TODO 7 ✅ Son katmanı değiştir
            #   ResNet'in son katmanının adı "fc": 512 giriş -> 1000 ImageNet sınıfı.
            #   Onu 512 giriş -> 1 çıkış (REAL/FAKE skoru) veren yeni bir katmanla değiştiriyoruz.
            #   Yeni katmanın ağırlıkları rastgele başlar; ağın geri kalanı ImageNet bilgisini taşır.
            self.net.fc = nn.Linear(self.net.fc.in_features, 1)
            son_katman = self.net.fc

        else:
            raise ValueError(f"Bilinmeyen ağ: {ad}")

        if dondur:
            # TODO 8 ✅ Dondurma (özellik çıkarıcı stratejisi)
            #   requires_grad = False -> loss.backward() bu ağırlığın gradyanını hesaplamaz,
            #   optimizer onu hiç güncellemez -> ImageNet'ten gelen bilgi olduğu gibi kalır.
            #   a) önce ağın TÜM parametrelerini dondur, b) sonra sadece yeni son katmanı aç.
            for p in self.net.parameters():
                p.requires_grad = False  # a) tüm ağı dondur
            for p in son_katman.parameters():
                p.requires_grad = True   # b) sadece yeni son katmanı aç

        # Normalizasyon sabitleri. register_buffer: modelle birlikte GPU'ya taşınır ama eğitilmez.
        self.register_buffer("ort", torch.tensor(IMAGENET_ORT).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        # 1) 32x32 -> 128x128 büyüt (bilinear interpolasyon)
        x = F.interpolate(x, size=GIRIS_BOYUTU, mode="bilinear", align_corners=False)
        # TODO 9 ✅ Normalize et -> ağdan geçir -> (N, 1) -> (N,)
        #   (x - ort) / std: her renk kanalını ImageNet'in ortalama ve std değerleriyle ölçekler.
        #   Model ImageNet görüntülerini bu ölçekte gördüğü için bizimkileri de aynı ölçekte görmeli.
        return self.net((x - self.ort) / self.std).squeeze(1)

    def gradcam_katmani(self):
        """Aşama 4'te Grad-CAM için: son konvolüsyon bloğu."""
        return self.net.layer4 if self.ad == "resnet18" else self.net.features[-1]


# ================================================================ 3) Frekans modeli
def spektrum(x):
    """
    Her görüntünün Fourier genlik spektrumu: (N, 3, 32, 32) -> (N, 1, 32, 32)

    1) Gri tonlamaya çevir: renk değil, desenlerin tekrar sıklığı bizi ilgilendiriyor.
    2) 2 boyutlu Fourier dönüşümü (FFT): görüntüyü "hangi sıklıkta tekrar eden
       desenlerden oluşuyor" diye ayrıştırır.
    3) fftshift: düşük frekansları (genel şekil, renk geçişleri) ortaya,
       yüksek frekansları (ince detay, keskin kenarlar, gürültü) kenarlara taşır.
    4) Genlik (abs) + log: değerler çok geniş aralıkta, log ile sıkıştırıyoruz.
    5) Her görüntüyü kendi içinde standartlaştır (ortalama 0, std 1).
    """
    gri = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
    cihaz = gri.device
    if cihaz.type == "mps":  # Apple GPU'da FFT desteği sınırlı olabilir, CPU'da hesapla
        gri = gri.cpu()
    f = torch.fft.fftshift(torch.fft.fft2(gri), dim=(-2, -1))
    genlik = torch.log1p(f.abs())
    ort = genlik.mean(dim=(-2, -1), keepdim=True)
    std = genlik.std(dim=(-2, -1), keepdim=True) + 1e-6
    return ((genlik - ort) / std).unsqueeze(1).to(cihaz)


def _conv_kol(giris_kanal, filtreler):
    """Makale CNN'iyle aynı yapıda conv kolu: her katman Conv(3x3) -> ReLU -> MaxPool(2x2)."""
    katmanlar = []
    for f in filtreler:
        katmanlar += [nn.Conv2d(giris_kanal, f, kernel_size=3), nn.ReLU(), nn.MaxPool2d(2)]
        giris_kanal = f
    return nn.Sequential(*katmanlar)


class FrekansCNN(nn.Module):
    """
    İki kollu model (kollar=("rgb", "frekans")):
      RGB kolu     -> makale CNN'inin conv kısmı (2 x 32 filtre): renk, doku, şekil
      Frekans kolu -> Fourier spektrumu üzerinde küçük bir CNN (16, 32 filtre): üretim izleri
    İki koldan gelen özellikler yan yana eklenir (concat) ve ortak bir
    sınıflandırıcıya (Dense 64 -> 1) verilir. Sınıflandırıcı makale modeliyle aynı.

    kollar=("frekans",) -> SADECE frekans kolu (karşılaştırma / ablasyon deneyi için)
    """

    def __init__(self, kollar=("rgb", "frekans")):
        super().__init__()
        self.kollar = kollar
        self.rgb = _conv_kol(3, [32, 32]) if "rgb" in kollar else None
        self.frek = _conv_kol(1, [16, 32]) if "frekans" in kollar else None
        n = 32 * 6 * 6 * len(kollar)  # her kol 32 kanal x 6 x 6 = 1152 sayı verir
        self.classifier = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        ozellikler = []
        if self.rgb is not None:
            ozellikler.append(self.rgb(x).flatten(1))             # (N, 1152)
        if self.frek is not None:
            ozellikler.append(self.frek(spektrum(x)).flatten(1))  # (N, 1152)
        return self.classifier(torch.cat(ozellikler, dim=1)).squeeze(1)

    def gradcam_katmani(self):
        kol = self.rgb if self.rgb is not None else self.frek
        return kol[3]  # kolun ikinci (son) conv katmanı


# ================================================================= Model listesi
MODELLER = {
    "makale_en_iyi": lambda: CifakeCNN(32, 2, (64,)),   # Makale Tablo 7: %93.55
    "makale_conv128": lambda: CifakeCNN(128, 2, ()),    # Makale özeti: %92.98
    "frekans_iki_kollu": lambda: FrekansCNN(("rgb", "frekans")),  # Aşama 3: RGB + Fourier
    "frekans_tek": lambda: FrekansCNN(("frekans",)),               # Aşama 3: sadece Fourier
}

# Makalede raporlanan doğrulama sonuçları (karşılaştırma için)
MAKALE_SONUCLARI = {
    "makale_en_iyi": {"accuracy": 0.9355, "precision": 0.925, "recall": 0.948, "f1": 0.936},
    "makale_conv128": {"accuracy": 0.9298},
}


def model_olustur(ad, pretrained=True):
    """
    ad örnekleri:
      'makale_en_iyi', 'makale_conv128'
      'conv64x3'                -> 64 filtreli, 3 conv katmanlı makale modeli (Tablo 2)
      'resnet18_dondur'         -> ResNet-18, sadece son katman eğitilir
      'resnet18_ince'           -> ResNet-18, tüm ağ ince ayarlanır
      'efficientnet_b0_dondur', 'efficientnet_b0_ince'
      'frekans_iki_kollu'       -> RGB + Fourier spektrumu (bizim modelimiz)
      'frekans_tek'             -> sadece Fourier spektrumu
    """
    m = re.fullmatch(r"conv(\d+)x(\d+)", ad)
    if m:
        return CifakeCNN(int(m[1]), int(m[2]), ())
    m = re.fullmatch(r"(resnet18|efficientnet_b0)_(dondur|ince)", ad)
    if m:
        return OnEgitimliModel(m[1], dondur=(m[2] == "dondur"), pretrained=pretrained)
    if ad not in MODELLER:
        raise ValueError(f"Bilinmeyen model: {ad}. Seçenekler: {list(MODELLER)}, "
                         "conv32x2, resnet18_dondur, resnet18_ince, efficientnet_b0_dondur, efficientnet_b0_ince")
    return MODELLER[ad]()


def parametre_say(model):
    """(toplam, eğitilebilir) parametre sayısı."""
    toplam = sum(p.numel() for p in model.parameters())
    egitilebilir = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return toplam, egitilebilir


# ================================================================ Kendini kontrol et
if __name__ == "__main__":
    import sys

    agirlik_indir = "--indirme" not in sys.argv  # test için: python src/models.py --indirme
    x = torch.rand(4, 3, 32, 32)

    for ad, beklenen in [("makale_en_iyi", 84_001), ("makale_conv128", 155_777),
                         ("frekans_tek", 78_657), ("frekans_iki_kollu", 162_529)]:
        n, _ = parametre_say(model_olustur(ad))
        cikti = model_olustur(ad)(x)
        print(f"{ad:24s} çıkış {tuple(cikti.shape)}, parametre {n:,}  "
              + ("✅" if n == beklenen and tuple(cikti.shape) == (4,) else f"❌ beklenen {beklenen:,}"))

    # Transfer öğrenme modelleri: (toplam parametre, dondurulunca eğitilebilir parametre)
    beklenenler = {
        "resnet18_ince": (11_177_025, 11_177_025),
        "resnet18_dondur": (11_177_025, 513),
        "efficientnet_b0_ince": (4_008_829, 4_008_829),
        "efficientnet_b0_dondur": (4_008_829, 1_281),
    }
    for ad, (bt, be) in beklenenler.items():
        model = model_olustur(ad, pretrained=agirlik_indir).eval()
        with torch.no_grad():
            cikti = model(x)
        t, e = parametre_say(model)
        dogru = (t, e) == (bt, be) and tuple(cikti.shape) == (4,)
        print(f"{ad:24s} çıkış {tuple(cikti.shape)}, toplam {t:,}, eğitilebilir {e:,}  "
              + ("✅" if dogru else f"❌ beklenen toplam {bt:,}, eğitilebilir {be:,}"))