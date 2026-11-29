"""
02 - Bir modeli eğit ve test et
 
Kullanım (proje ana klasöründeyken):
    python src/02_egitim.py --epochs 1 --subset 0.05        # 1-2 dakikalık hızlı deneme
    python src/02_egitim.py                                  # makalenin en iyi modeli, tam eğitim
    python src/02_egitim.py --model makale_conv128           # makalenin 128 filtreli modeli
    python src/02_egitim.py --model conv64x2 --sabir 6 --epochs 30 --etiket _uzun
                                                  # farklı ayarla, eski sonucun üzerine yazmadan
    python src/02_egitim.py --model resnet18_dondur --epochs 5               # transfer öğrenme
    python src/02_egitim.py --model resnet18_ince --epochs 5 --lr 1e-4       # ince ayar: küçük lr
 
Çıktılar:
    models/<model>.pth                       en iyi ağırlıklar (GitHub'a gitmez)
    outputs/<model>/metrikler.json           test sonuçları + makaleyle karşılaştırma
    outputs/<model>/egitim_egrisi.png        loss / accuracy grafikleri  -> rapora
    outputs/<model>/confusion_matrix.png                                  -> rapora
"""

import argparse

from trainer import egit

p = argparse.ArgumentParser()
p.add_argument("--model", default="makale_en_iyi")
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--lr", type=float, default=1e-3, help="Öğrenme oranı (learning rate)")
p.add_argument("--batch", type=int, default=128)
p.add_argument("--sabir", type=int, default=3, help="Erken durdurma sabrı (epoch)")
p.add_argument("--subset", type=float, default=1.0, help="Eğitim verisinin ne kadarı kullanılsın (0-1)")
p.add_argument("--etiket", default="", help="Çıktı adına eklenir, ör. _uzun -> outputs/conv64x2_uzun/")
a = p.parse_args()

egit(a.model, epochs=a.epochs, lr=a.lr, batch=a.batch, sabir=a.sabir, subset=a.subset,
     etiket=a.etiket)