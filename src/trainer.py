"""
Ortak eğitim ve değerlendirme fonksiyonları. Bütün eğitim script'leri bunu kullanır.

Her batch'te: ileri yayılım -> kayıp -> gradyanları sıfırla -> geri yayılım -> güncelleme
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import json
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from tqdm import tqdm

from bozulmalar import rastgele_boz
from data import PROJE, SINIFLAR, gpu_hazirla, veri_yukleyicileri
from models import MAKALE_SONUCLARI, model_olustur, parametre_say

MODEL_KLASOR = PROJE / "models"
CIKTI_KLASOR = PROJE / "outputs"


def seed_ayarla(seed=1):
    """Rastgeleliği sabitler: aynı kod her çalıştırmada aynı sonucu versin. Makalede de seed=1."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cihaz_sec():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Mac'teki Apple GPU
    return torch.device("cpu")


def _epoch(model, dl, kayip_fn, cihaz, opt=None, bozma=False):
    """
    Verinin tamamının modelden bir kez geçmesi = 1 epoch.
    opt verilirse EĞİTİM yapar (ağırlıklar güncellenir),
    verilmezse sadece DEĞERLENDİRME yapar (doğrulama verisi için).
    """
    egitim = opt is not None
    model.train(egitim)
    top_kayip, dogru, n = 0.0, 0, 0
    with torch.set_grad_enabled(egitim):
        for x, y in tqdm(dl, leave=False, desc="eğitim" if egitim else "doğrulama"):
            x, y = gpu_hazirla(x, cihaz), y.float().to(cihaz)
            if egitim and bozma:
                x = rastgele_boz(x)     # veri artırma: sadece EĞİTİM görüntüleri bozulur
            out = model(x)              # 1) İLERİ YAYILIM: tahmin (logit)
            kayip = kayip_fn(out, y)    # 2) KAYIP: tahmin ne kadar yanlış?

            if egitim:
                # TODO 5 ✅ Geri yayılım ve güncelleme
                #   zero_grad: PyTorch gradyanları üst üste toplar; her batch'te önce sıfırlamazsak
                #              önceki batch'lerin gradyanları birikir ve model yanlış yöne gider.
                #   backward : zincir kuralıyla her ağırlık için ∂kayıp/∂w hesaplanır (autograd).
                #   step     : w ← w − lr · gradyan (Adam: momentum + ağırlık başına uyarlanan lr).
                opt.zero_grad()         # 3a) önceki batch'in gradyanlarını sıfırla
                kayip.backward()        # 3b) GERİ YAYILIM: her w için ∂kayıp/∂w hesapla
                opt.step()              # 4)  GÜNCELLEME: w ← w − lr · gradyan

            top_kayip += kayip.item() * len(y)
            # TODO 6 ✅ Doğru tahmin sayısı
            #   out > 0  <=>  sigmoid(out) > 0.5  <=>  model "REAL (1)" diyor.
            #   Tahmin == gerçek etiket -> True/False dizisi; .sum() True'ları sayar, .item() sayıya çevirir.
            #   DİKKAT: bu satırlar for döngüsünün İÇİNDE olmalı, yoksa sadece son batch sayılır.
            dogru += ((out > 0).float() == y).sum().item()   # doğru tahmin sayısı
            n += len(y)
    return top_kayip / n, dogru / n


@torch.no_grad()
def tahmin_al(model, dl, cihaz):
    """Her görüntü için REAL olma olasılığı (0-1) ve gerçek etiketler."""
    model.eval()
    olas, ys = [], []
    for x, y in tqdm(dl, leave=False, desc="test"):
        olas.append(torch.sigmoid(model(gpu_hazirla(x, cihaz))).cpu())
        ys.append(y)
    return torch.cat(olas).numpy(), torch.cat(ys).numpy()


def metrikler(y, olas):
    t = (olas > 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, t),
        "precision": precision_score(y, t, zero_division=0),  # pozitif sınıf: REAL
        "recall": recall_score(y, t, zero_division=0),
        "f1": f1_score(y, t, zero_division=0),
        "roc_auc": roc_auc_score(y, olas) if len(set(y)) > 1 else float("nan"),
    }


def model_yukle(ad, cihaz):
    """
    Eğitilmiş bir modeli models/ klasöründen yükler (Grad-CAM, dayanıklılık testi, demo için).
    ad etiketli olabilir (ör. "frekans_iki_kollu_uzun"): asıl model adı, eğitimde kaydedilen
    outputs/<ad>/metrikler.json dosyasındaki "model" alanından okunur.
    """
    yol = MODEL_KLASOR / f"{ad}.pth"
    if not yol.exists():
        raise SystemExit(f"[HATA] {yol} yok. Önce bu modeli 02_egitim.py ile eğit.")
    temel_ad = ad
    json_yolu = CIKTI_KLASOR / ad / "metrikler.json"
    if json_yolu.exists():
        temel_ad = json.loads(json_yolu.read_text(encoding="utf-8")).get("model", ad)
    m = model_olustur(temel_ad, pretrained=False)  # ağırlıklar zaten .pth dosyasından gelecek
    m.load_state_dict(torch.load(yol, map_location="cpu"))
    return m.to(cihaz).eval()


def _grafikler(gecmis, cm, klasor):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    ep = range(1, len(gecmis["train_loss"]) + 1)
    a1.plot(ep, gecmis["train_loss"], "o-", label="Eğitim")
    a1.plot(ep, gecmis["val_loss"], "o-", label="Doğrulama")
    a1.set(title="Kayıp (Loss)", xlabel="Epoch")
    a1.legend()
    a2.plot(ep, gecmis["train_acc"], "o-", label="Eğitim")
    a2.plot(ep, gecmis["val_acc"], "o-", label="Doğrulama")
    a2.set(title="Doğruluk (Accuracy)", xlabel="Epoch")
    a2.legend()
    plt.tight_layout()
    plt.savefig(klasor / "egitim_egrisi.png", dpi=150)
    plt.close()

    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=SINIFLAR, yticklabels=SINIFLAR)
    plt.xlabel("Tahmin")
    plt.ylabel("Gerçek")
    plt.title("Confusion Matrix (Test)")
    plt.tight_layout()
    plt.savefig(klasor / "confusion_matrix.png", dpi=150)
    plt.close()


def egit(model_adi, epochs=15, lr=1e-3, batch=128, sabir=3, subset=1.0, grafik=True, etiket="", bozma=False):
    """
    Modeli eğitir. Her epoch sonunda doğrulama doğruluğuna bakar:
      - iyileştiyse ağırlıkları kaydeder,
      - 'sabir' kadar epoch iyileşmezse durur (erken durdurma / early stopping).
    En sonda en iyi ağırlıklarla TEST setinde değerlendirir.
    """
    seed_ayarla(1)
    cihaz = cihaz_sec()
    kayit_adi = model_adi + etiket  # ör. "conv64x2_uzun": eski sonuçların üzerine yazmamak için
    klasor = CIKTI_KLASOR / kayit_adi
    klasor.mkdir(parents=True, exist_ok=True)
    MODEL_KLASOR.mkdir(exist_ok=True)
    yol = MODEL_KLASOR / f"{kayit_adi}.pth"

    train_dl, val_dl, test_dl = veri_yukleyicileri(batch, subset=subset)
    model = model_olustur(model_adi).to(cihaz)
    n_param, n_egit = parametre_say(model)
    print(f"\n### {kayit_adi} | sabır: {sabir} | cihaz: {cihaz} | parametre: {n_param:,} "
          f"(eğitilebilir: {n_egit:,}) | lr: {lr} | veri artırma: {'açık' if bozma else 'kapalı'} | "
          f"eğitim: {len(train_dl.dataset)} doğrulama: {len(val_dl.dataset)} test: {len(test_dl.dataset)}")

    kayip_fn = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy, tek adımda
    # Sadece eğitilebilir (dondurulmamış) parametreler optimizer'a verilir
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    gecmis = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    en_iyi, sayac, t0 = 0.0, 0, time.time()
    for ep in range(1, epochs + 1):
        tl, ta = _epoch(model, train_dl, kayip_fn, cihaz, opt, bozma=bozma)
        vl, va = _epoch(model, val_dl, kayip_fn, cihaz)
        for k, v in zip(gecmis, [tl, ta, vl, va]):
            gecmis[k].append(v)
        not_ = ""
        if va > en_iyi:
            en_iyi, sayac = va, 0
            torch.save(model.state_dict(), yol)
            not_ = "  <- en iyi, kaydedildi"
        else:
            sayac += 1
        print(f"Epoch {ep:2d} | train loss {tl:.4f} acc {ta:.4f} | val loss {vl:.4f} acc {va:.4f}{not_}")
        if sayac >= sabir:
            print(f"{sabir} epoch boyunca iyileşme yok -> erken durdurma.")
            break
    sure = (time.time() - t0) / 60

    model.load_state_dict(torch.load(yol, map_location=cihaz))
    olas, y = tahmin_al(model, test_dl, cihaz)
    sonuc = metrikler(y, olas)
    cm = confusion_matrix(y, (olas > 0.5).astype(int))
    if grafik:
        _grafikler(gecmis, cm, klasor)

    makale = MAKALE_SONUCLARI.get(model_adi, {})
    print(f"\n=== TEST SONUÇLARI ===\n{'Metrik':10s} {'Bizim':>8s} {'Makale':>8s}")
    for k, v in sonuc.items():
        print(f"{k:10s} {v:8.4f} {makale[k]:8.4f}" if k in makale else f"{k:10s} {v:8.4f} {'-':>8s}")
    print(f"Süre: {sure:.1f} dk")

    kayit = {
        "model": model_adi, "etiket": etiket, "bozma": bozma, "sabir": sabir, "max_epoch": epochs, "parametre": n_param, "egitilebilir_parametre": n_egit, "lr": lr, "batch": batch, "subset": subset,
        "cihaz": str(cihaz), "egitim_suresi_dk": round(sure, 2),
        "epoch_sayisi": len(gecmis["train_loss"]), "en_iyi_val_acc": round(en_iyi, 4),
        "test": {k: round(float(v), 4) for k, v in sonuc.items()},
        "makale": makale, "confusion_matrix": cm.tolist(), "gecmis": gecmis,
    }
    with open(klasor / "metrikler.json", "w", encoding="utf-8") as f:
        json.dump(kayit, f, ensure_ascii=False, indent=2)
    print(f"Sonuçlar: {klasor}")
    return kayit