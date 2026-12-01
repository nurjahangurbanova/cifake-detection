"""
Görüntü bozulmaları: eğitim sırasında veri artırma (data augmentation) için.

MANTIK
  Dayanıklılık testinde gördük ki modeller ince detaylara (yüksek frekanslara) aşırı
  bağımlı: biraz bulanıklık ya da sıkıştırma onları çökertiyor. Çözüm fikri:
  Eğitim sırasında görüntülerin bir kısmını BİLEREK bozmak. Model, bozulmuş bir
  görüntüde de doğru cevabı vermek zorunda kalınca sadece kırılgan ince izlere değil,
  daha sağlam ipuçlarına da bakmayı öğrenir.

  Her batch'te görüntülerin yarısı temiz kalır, diğer yarısı rastgele şunlardan birini alır:
    - JPEG sıkıştırma (kalite 30-95)
    - Gauss bulanıklığı (sigma 0.3-1.5)
    - Gauss gürültüsü (std 0.01-0.10)
  Şiddet her seferinde rastgele seçilir, böylece model hafif ve ağır bozulmaların hepsini görür.

  Not: Doğrulama ve test verisine DOKUNULMAZ. Sadece eğitim görüntüleri bozulur.
"""

import io
import random

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


def jpeg(x, kalite):
    """x: float [0, 1] (N, 3, H, W), herhangi bir cihazda -> JPEG'e kaydedilip geri okunmuş hali."""
    cihaz = x.device
    u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    cikti = []
    for img in u8:
        tampon = io.BytesIO()
        Image.fromarray(img.permute(1, 2, 0).numpy()).save(tampon, format="JPEG", quality=kalite)
        tampon.seek(0)
        arr = np.array(Image.open(tampon).convert("RGB"))
        cikti.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(cikti).float().div(255.0).to(cihaz)


def bulaniklik(x, sigma):
    return TF.gaussian_blur(x, kernel_size=5, sigma=sigma)


def gurultu(x, std):
    return (x + torch.randn_like(x) * std).clamp(0, 1)


def rastgele_boz(x, olasilik=0.5):
    """
    Bir batch'teki görüntülerin yaklaşık 'olasilik' kadarını rastgele bozar.
    x: float [0, 1] (N, 3, 32, 32) -> aynı şekilde, bir kısmı bozulmuş
    """
    n = len(x)
    bozulacak = torch.rand(n) < olasilik
    tur = torch.randint(0, 3, (n,))
    x = x.clone()
    for t in range(3):
        idx = torch.nonzero(bozulacak & (tur == t)).squeeze(1)
        if len(idx) == 0:
            continue
        idx = idx.to(x.device)
        if t == 0:
            x[idx] = jpeg(x[idx], random.randint(30, 95))
        elif t == 1:
            x[idx] = bulaniklik(x[idx], random.uniform(0.3, 1.5))
        else:
            x[idx] = gurultu(x[idx], random.uniform(0.01, 0.10))
    return x