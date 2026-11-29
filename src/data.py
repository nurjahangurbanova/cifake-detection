"""
Veri yükleme yardımcıları (diğer script'ler buradan import eder).

NEDEN BÖYLE?
  120.000 küçük JPEG dosyasını her epoch'ta diskten tek tek okumak çok yavaştır.
  Bu yüzden ilk çalıştırmada hepsini bir kez okuyup tek bir dosyaya
  (data/cache_32.pt, ~370 MB) kaydediyoruz. Sonraki çalıştırmalarda veri
  saniyeler içinde belleğe yüklenir ve eğitim çok hızlanır.

Etiketler: FAKE = 0, REAL = 1  (makaledeki etiketleme ile aynı)
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

PROJE = Path(__file__).resolve().parent.parent
VERI = PROJE / "data"
CACHE = VERI / "cache_32.pt"
SINIFLAR = ["FAKE", "REAL"]
UZANTILAR = {".jpg", ".jpeg", ".png", ".webp"}


def goruntu_hazirla(img: Image.Image) -> np.ndarray:
    """
    Herhangi bir görüntüyü modele uygun hale getirir:
    ortadan kare kırp -> 32x32'ye küçült (bilinear, makaledeki gibi).
    Midjourney testi ve demo uygulaması da bunu kullanır.
    """
    img = img.convert("RGB")
    if img.size != (32, 32):
        w, h = img.size
        k = min(w, h)
        sol, ust = (w - k) // 2, (h - k) // 2
        img = img.crop((sol, ust, sol + k, ust + k)).resize((32, 32), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def klasor_oku(klasor: Path):
    """Bir klasördeki tüm görüntüleri (N, 3, 32, 32) uint8 tensöre çevirir."""
    dosyalar = sorted(p for p in klasor.iterdir() if p.suffix.lower() in UZANTILAR)
    xs = []
    for p in tqdm(dosyalar, desc=klasor.name, leave=False):
        with Image.open(p) as im:
            xs.append(goruntu_hazirla(im))
    if not xs:
        return torch.empty(0, 3, 32, 32, dtype=torch.uint8), []
    return torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous(), dosyalar


def tensor_veri():
    """Tüm veri setini bellekte tensör olarak döndürür (gerekirse önbelleği oluşturur)."""
    if CACHE.exists():
        return torch.load(CACHE)
    print("İlk çalıştırma: 120.000 görüntü okunup önbelleğe alınıyor (birkaç dakika sürer)...")
    d = {}
    for bolum in ["train", "test"]:
        xs, ys = [], []
        for etiket, sinif in enumerate(SINIFLAR):
            klasor = VERI / bolum / sinif
            if not klasor.exists():
                raise SystemExit(f"[HATA] Bulunamadı: {klasor}. Veri setini data/ içine çıkar.")
            x, _ = klasor_oku(klasor)
            xs.append(x)
            ys.append(torch.full((len(x),), etiket, dtype=torch.long))
        d[f"{bolum}_x"], d[f"{bolum}_y"] = torch.cat(xs), torch.cat(ys)
    torch.save(d, CACHE)
    print(f"Önbellek kaydedildi: {CACHE}")
    return d


def veri_yukleyicileri(batch_size=128, val_orani=0.1, seed=1, subset=1.0):
    """
    train/ -> %90 eğitim + %10 doğrulama (validation)
    test/  -> en sondaki nihai değerlendirme, eğitim sırasında hiç görülmez
    subset < 1 ise eğitim verisinin sadece o kadarı kullanılır (hızlı deneme için)
    """
    d = tensor_veri()
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(d["train_y"]), generator=g)
    if subset < 1.0:
        perm = perm[: int(len(perm) * subset)]
    n_val = int(len(perm) * val_orani)
    val_i, tr_i = perm[:n_val], perm[n_val:]

    train = TensorDataset(d["train_x"][tr_i], d["train_y"][tr_i])
    val = TensorDataset(d["train_x"][val_i], d["train_y"][val_i])
    test = TensorDataset(d["test_x"], d["test_y"])
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g),
        DataLoader(val, batch_size=batch_size),
        DataLoader(test, batch_size=batch_size),
    )


def gpu_hazirla(x, cihaz):
    """uint8 [0, 255] -> float [0, 1], doğrudan GPU üzerinde."""
    return x.to(cihaz).float().div_(255.0)