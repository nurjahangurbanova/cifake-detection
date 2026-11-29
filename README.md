# CIFAKE: Yapay Zekâ ile Üretilmiş Görüntülerin Tespiti

Kocaeli Üniversitesi, Yapay Sinir Ağları dersi proje çalışması.

Bir görüntünün gerçek fotoğraf mı yoksa yapay zekâ (Stable Diffusion) üretimi mi olduğunu evrişimsel sinir ağları (CNN) ile tespit ediyoruz. Referans makaleyi yeniden üretip transfer öğrenme, frekans analizi, açıklanabilirlik ve farklı üreticilerle genelleme testleriyle genişletiyoruz.

**Referans makale:** Bird, J. J., & Lotfi, A. (2024). CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images. _IEEE Access_, 12, 15642–15650. https://doi.org/10.1109/ACCESS.2024.3356122

## Ekip

- Nurjahan Gurbanova
- Asaf Erdem Kılıç

## Sonuçlar

| Model                             | Parametre | Accuracy | Precision | Recall | F1     | ROC-AUC | Makale Acc. |
| --------------------------------- | --------- | -------- | --------- | ------ | ------ | ------- | ----------- |
| Makale CNN (2×32 conv + 64 dense) | 84.001    | 0.9346   | 0.9338    | 0.9356 | 0.9347 | 0.9839  | 0.9355      |
| Makale CNN (2×128 conv)           | 155.777   | 0.9323   | 0.9511    | 0.9115 | 0.9309 | 0.9826  | 0.9298      |

Not: Makale sonuçlarını doğrulama setinde raporluyor. Bizim sonuçlarımız, eğitimde hiç kullanılmayan 20.000 görüntülük test setinden.

## Kurulum

```bash
git clone https://github.com/nurjahangurbanova/cifake-detection.git
cd cifake-detection
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Veri seti

Veri seti boyutu nedeniyle repoda yoktur. Kaggle'dan **"CIFAKE: Real and AI-Generated Synthetic Images"** (birdy654) veri setini indirip `data/` klasörüne çıkarın:

```
data/train/REAL   data/train/FAKE
data/test/REAL    data/test/FAKE
```

İlk çalıştırmada görüntüler okunup `data/cache_32.pt` önbelleğine kaydedilir (birkaç dakika). Sonraki çalıştırmalar saniyeler sürer.

## Çalıştırma

```bash
python src/01_veri_kontrol.py                       # veri setini kontrol et
python src/models.py                                # model yapısını kontrol et
python src/02_egitim.py                             # makalenin en iyi CNN'ini eğit
python src/02_egitim.py --model makale_conv128      # makalenin 128 filtreli CNN'i
python src/02_egitim.py --epochs 1 --subset 0.05    # hızlı deneme
```

Sonuçlar `outputs/<model>/` klasörüne kaydedilir: `metrikler.json`, `egitim_egrisi.png`, `confusion_matrix.png`.

## Proje yapısı

```
cifake-detection/
├── data/                 # veri seti (git'e eklenmez)
├── models/               # eğitilmiş model ağırlıkları (git'e eklenmez)
├── outputs/              # grafikler ve sonuçlar
└── src/
    ├── 01_veri_kontrol.py    # veri setini kontrol eder
    ├── 02_egitim.py          # modeli eğitir ve test eder
    ├── data.py               # veri yükleme ve önbellek
    ├── models.py             # model tanımları
    └── trainer.py            # ortak eğitim / değerlendirme kodu
```

## Yol haritası

- [x] Veri kontrolü
- [x] **Aşama 1:** Makaledeki CNN'in yeniden üretilmesi
- [x] **Aşama 1:** Mimari arama (makale Tablo 2: 12 farklı CNN yapısı)
- [ ] **Aşama 2:** Transfer öğrenme (ResNet-18, EfficientNet-B0)
- [ ] **Aşama 3:** Frekans analizi ve iki kollu model (RGB + Fourier)
- [ ] **Aşama 4:** Grad-CAM ile açıklanabilirlik ve dayanıklılık testleri
- [ ] **Aşama 5:** Midjourney / DALL-E görselleriyle genelleme testi
- [ ] **Aşama 6:** Demo web uygulaması
- [ ] IEEE rapor ve sunum
