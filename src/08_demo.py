"""
08 - Demo: tarayıcıda görsel yükle, modeller "gerçek mi, yapay zekâ mı?" desin.

Sunumda canlı göstermek için. Tarayıcıda açılan bir sayfa:
  1) Bir görsel yükle (ya da sürükle bırak)
  2) Her model için REAL / FAKE tahmini ve güven yüzdesi
  3) Seçilen modelin Grad-CAM ısı haritası: model görüntünün neresine bakarak karar verdi?
  4) Modelin gördüğü 32x32 hali (CIFAKE görüntüleri bu boyutta)

Kurulum (bir kere):
    pip install gradio

Çalıştırma (proje ana klasöründeyken):
    python src/08_demo.py
  -> Terminalde çıkan adresi (http://127.0.0.1:7860) tarayıcıda aç. Kapatmak için Ctrl + C.
"""

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # internete istatistik gönderme

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from data import goruntu_hazirla
from trainer import MODEL_KLASOR, cihaz_sec, model_yukle

# Demoda gösterilecek modeller: (dosya adı, ekranda görünen ad)
MODELLER = [
    ("frekans_iki_kollu_boz", "İki kollu + veri artırma (bizim, 163 bin parametre)"),
    ("makale_en_iyi_uzun", "Makale CNN (84 bin parametre)"),
    ("resnet18_ince", "ResNet-18 ince ayar (11.2 milyon parametre)"),
    ("efficientnet_b0_ince", "EfficientNet-B0 ince ayar (4 milyon parametre)"),
]

CIHAZ = cihaz_sec()
YUKLU = {}
for dosya, ad in MODELLER:
    if (MODEL_KLASOR / f"{dosya}.pth").exists():
        YUKLU[ad] = model_yukle(dosya, CIHAZ)
    else:
        print(f"[atlandı] {dosya}.pth bulunamadı")
if not YUKLU:
    raise SystemExit("Hiç eğitilmiş model bulunamadı.")
print(f"{len(YUKLU)} model yüklendi ({CIHAZ}).")


def grad_cam(model, x):
    """Seçilen modelin kararı için ısı haritası (32x32, 0-1). Mantık için bkz. 05_gradcam.py"""
    kayit = {}

    def kanca(modul, girdi, cikti):
        kayit["akt"] = cikti
        cikti.register_hook(lambda g: kayit.__setitem__("grad", g))

    h = model.gradcam_katmani().register_forward_hook(kanca)
    try:
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logit = model(x)
            (logit * torch.sign(logit.detach())).sum().backward()  # modelin KENDİ kararını açıkla
        w = kayit["grad"].mean(dim=(2, 3), keepdim=True)
        harita = F.relu((w * kayit["akt"]).sum(1, keepdim=True))
        harita = F.interpolate(harita, size=(32, 32), mode="bilinear", align_corners=False)[0, 0]
        return (harita / (harita.max() + 1e-8)).detach().cpu().numpy()
    finally:
        h.remove()
        model.zero_grad()


def tahmin_et(gorsel, gradcam_modeli):
    if gorsel is None:
        return None, None, None, "Bir görsel yükle."
    gorsel = ImageOps.exif_transpose(gorsel).convert("RGB")
    kucuk = goruntu_hazirla(gorsel)  # ortadan kare kırp + 32x32 (eğitimdeki gibi)
    x = torch.from_numpy(kucuk).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(CIHAZ)

    sonuclar = {}
    satirlar = []
    for ad, model in YUKLU.items():
        with torch.no_grad():
            p_real = float(torch.sigmoid(model(x))[0])
        karar = "✅ GERÇEK" if p_real > 0.5 else "🤖 YAPAY ZEKÂ"
        satirlar.append(f"| {ad} | {karar} | %{100 * max(p_real, 1 - p_real):.1f} |")
        sonuclar[ad] = p_real

    tablo = "| Model | Karar | Güven |\n|---|---|---|\n" + "\n".join(satirlar)
    gercek_oy = sum(p > 0.5 for p in sonuclar.values())
    ozet = (f"**{len(sonuclar)} modelden {gercek_oy} tanesi 'gerçek', "
            f"{len(sonuclar) - gercek_oy} tanesi 'yapay zekâ' dedi.**\n\n" + tablo +
            "\n\n*Not: Modeller sadece CIFAKE (Stable Diffusion 1.4, 32x32) ile eğitildi. "
            "ChatGPT / Gemini gibi yeni üreticilerde yanılabilirler (bkz. Aşama 5).*")

    secili = YUKLU.get(gradcam_modeli) or next(iter(YUKLU.values()))
    harita = grad_cam(secili, x)
    renkli = (cm.jet(harita)[..., :3] * 255).astype(np.uint8)
    ust_uste = (0.5 * kucuk + 0.5 * renkli).astype(np.uint8)

    buyut = lambda a: Image.fromarray(a).resize((256, 256), Image.NEAREST)
    p_secili = sonuclar[gradcam_modeli] if gradcam_modeli in sonuclar else next(iter(sonuclar.values()))
    etiketler = {"Gerçek": p_secili, "Yapay zekâ": 1 - p_secili}
    return etiketler, buyut(kucuk), buyut(ust_uste), ozet


with gr.Blocks(title="Gerçek mi, Yapay Zekâ mı?") as demo:
    gr.Markdown("# 🔍 Gerçek mi, Yapay Zekâ mı?\n"
                "CIFAKE veri setiyle eğitilmiş sinir ağları bir görselin gerçek fotoğraf mı "
                "yoksa yapay zekâ üretimi mi olduğunu tahmin ediyor. "
                "*Kocaeli Üniversitesi, Yapay Sinir Ağları dersi projesi.*")
    with gr.Row():
        with gr.Column():
            giris = gr.Image(type="pil", label="Görsel yükle")
            model_sec = gr.Dropdown(list(YUKLU), value=next(iter(YUKLU)), label="Grad-CAM için model")
            buton = gr.Button("Tahmin et", variant="primary")
        with gr.Column():
            etiket = gr.Label(label="Seçilen modelin kararı")
            with gr.Row():
                kucuk_gorsel = gr.Image(label="Modelin gördüğü (32x32)")
                isi_haritasi = gr.Image(label="Grad-CAM: modelin baktığı yer")
    ozet = gr.Markdown()
    buton.click(tahmin_et, [giris, model_sec], [etiket, kucuk_gorsel, isi_haritasi, ozet])
    giris.upload(tahmin_et, [giris, model_sec], [etiket, kucuk_gorsel, isi_haritasi, ozet])
    model_sec.change(tahmin_et, [giris, model_sec], [etiket, kucuk_gorsel, isi_haritasi, ozet])

if __name__ == "__main__":
    demo.launch()