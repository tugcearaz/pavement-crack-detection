# Yol Yüzeyi Çatlak Tespiti ve Hasar Analizi

Yol (asfalt) fotoğraflarındaki çatlakları klasik görüntü işleme yöntemleriyle bulan ve hasarı sayısal olarak ölçen Python uygulaması. Derin öğrenme ya da eğitim verisi gerektirmez.

*Pavement crack detection and damage measurement with classical image processing (OpenCV). Compares five detection methods on the CrackForest dataset and reports damage ratio, crack length, width, type and severity.*

Bartın Üniversitesi Bilgisayar Mühendisliği, Görüntü İşlemenin Temelleri dersi ekip projesi.

**Ekip:** Tuğçenur Araz, Ahmet Furkan Sav, Mustafa Alperen Yüksel

![Örnek çıktı: orijinal görüntü, tespit edilen çatlaklar ve hasar yoğunluk haritası](docs/ornek_panel.png)

## Nasıl çalışır?

1. **Ön işleme:** Gri seviyeye çevirme, CLAHE ile kontrast iyileştirme, median ve bilateral filtre ile gürültü giderme
2. **Tespit:** Black-hat dönüşümü ile ince ve koyu yapıların öne çıkarılması, ardından histerezis eşikleme
3. **Son işleme:** Morfolojik açma ve kapama, çatlağa benzemeyen küçük ve yuvarlak bileşenlerin elenmesi
4. **Ölçüm:** Piksel ve ızgara bazlı hasar oranı, çatlak uzunluğu, genişliği, tipi ve hasar seviyesi

![Yöntemin adımları](docs/yontem_adimlari.png)

## Sonuçlar

Parametreler CrackForest veri setinin ilk 40 görüntüsünde ayarlandı. Sonuçlar, ayar sırasında kullanılmayan 78 test görüntüsünün ortalamasıdır. Kesinlik, duyarlılık ve F1 hesabında 2 piksel tolerans kullanıldı, IoU toleranssızdır.

| Yöntem | Kesinlik | Duyarlılık | F1 | IoU | ms/görüntü |
|---|---:|---:|---:|---:|---:|
| Otsu eşikleme | 0.095 | 0.956 | 0.162 | 0.043 | 17 |
| Adaptif eşikleme | 0.653 | 0.781 | 0.677 | 0.299 | 30 |
| Canny | 0.524 | 0.539 | 0.481 | 0.119 | 10 |
| Sato sırt filtresi | 0.697 | 0.845 | **0.748** | **0.347** | 161 |
| **Black-hat + histerezis (önerilen)** | **0.702** | 0.775 | 0.714 | 0.316 | 21 |

- En yüksek F1 değerini Sato filtresi veriyor. Önerilen yöntem 0,034 puan geride, ancak yaklaşık 8 kat hızlı.
- Ablasyon çalışmasında CLAHE, gürültü giderme, histerezis ve son işleme adımlarından herhangi birini çıkarmak F1 değerini 0,10–0,20 puan düşürüyor.
- Çatlak tipi %89,7 oranında doğru belirleniyor.

Süreler bilgisayara göre değişir. Ayrıntılı tablolar [`results/`](results) klasöründedir.

![Yöntemlerin görsel karşılaştırması](docs/yontem_karsilastirma.png)

### Sınırlılıklar

- Hasar seviyesi (hafif, orta, ağır) etiketle yalnızca %51,3 oranında uyuşuyor. İnce kılcal çatlakların kaçırılması bunun başlıca nedeni.
- Test görüntülerinin çoğu enine çatlak içeriyor, bu nedenle tip doğruluğu diğer çatlak tipleri için temkinli yorumlanmalı.

## Kurulum

```bash
git clone https://github.com/tugcearaz/pavement-crack-detection.git
cd pavement-crack-detection
pip install -r requirements.txt
```

## Kullanım

Kendi fotoğrafınızda çatlak tespiti:

```bash
python detect.py yol.jpg --out cikti
```

Bir klasördeki tüm görüntüler, ölçek bilgisi (mm/piksel) ve farklı bir yöntemle:

```bash
python detect.py fotograflar/ --method sato --mm-per-px 0.5 --out cikti
```

Yöntemler: `blackhat` (varsayılan), `sato`, `adaptive`, `canny`, `otsu`.

Her görüntü için çatlak maskesi, bindirme, ısı haritası ve birleşik panel üretilir. Tüm görüntülerin özeti `rapor.csv` ve `rapor.json` dosyalarına yazılır.

### Deneyleri yeniden üretmek

Veri seti depoya eklenmedi. [CrackForest](https://github.com/cuilimeng/CrackForest-dataset) deposundaki `image` ve `groundTruth` klasörlerini `data/` altına koyup şunu çalıştırın:

```bash
python evaluate.py
```

## Dosyalar

| Dosya | İçerik |
|---|---|
| `crack_detector.py` | Ön işleme, beş tespit yöntemi, son işleme, hasar ölçümü ve metrikler |
| `detect.py` | Kendi görüntülerinizde tespit ve hasar raporu |
| `evaluate.py` | Karşılaştırma, ablasyon ve dayanıklılık deneyleri |
| `dataset.py` | CrackForest veri seti yükleyicisi |
| `results/` | Deney sonuçları |

## Teknolojiler

Python, OpenCV, scikit-image, NumPy, SciPy, Pandas, Matplotlib

## Kaynak

Shi, Y., Cui, L., Qi, Z., Meng, F., Chen, Z. (2016). Automatic Road Crack Detection Using Random Structured Forests. *IEEE Transactions on Intelligent Transportation Systems*, 17(12).
