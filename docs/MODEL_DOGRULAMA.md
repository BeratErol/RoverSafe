# Model doğrulama

## Kapsam ve ölçüt

Yüzey sınıfları fiziksel güvenlik etiketi değildir. RGB görüntülerden taşıma kapasitesi, kayma veya gerçek yük altındaki hareket sınırları doğrulanmaz. Yer kamerası ve hava görüntüsü modelleri ayrı tutulur; modelin bakış açısı metre tabanlı akışta kontrol edilir.

Önceden tanımlanan semantik kabul koşulu hem doğrulamada hem testte **precision ≥ 0,80 ve recall ≥ 0,40** değerleridir. Bunlar proje kalite eşikleridir; yarışma veya üretici standardı değildir. Eşik yalnızca doğrulama kümesinde seçilir. Uygun aday yoksa en yüksek F1 kaydedilir ancak kabul durumu false kalır. Test sonucu eşiği yeniden ayarlamak için kullanılmaz.

## İlk yöntemlerin deneyleri

| Deney | Test precision | Test recall | Test IoU | Kabul |
| --- | ---: | ---: | ---: | --- |
| Doğal arazi renk/doku tabanı, yeni 16 görüntüde tekrar | %73,75 | %68,34 | %54,97 | Karşılaştırma tabanı |
| Doğal arazi bağlam modeli, yeni 16 görüntü | %97,70 | %88,66 | %86,85 | Doğrulama ve test geçti |
| Hava bağlam modeli, Potsdam regresyonu | %69,49 | %61,95 | %48,70 | Geçmedi |
| Ek hava geliştirme verili bağlam modeli, Potsdam regresyonu | %67,52 | %57,95 | %45,32 | Geçmedi |

Yer modeli, 36 geliştirme ve 16 doğrulama görüntüsüyle eğitildi/seçildi. Yeni test, `trail-13` ve `trail-15` sekanslarından sabit örnekleme ile alınmış 16 RUGD görüntüsüdür. Bu sekanslar önceki eğitim, doğrulama ve test protokolünden ayrıdır. Aynı sekansın kareleri birbiriyle ilişkili olabilir; bu, 16 bağımsız saha veya coğrafi bölge anlamına gelmez. Dirt/asphalt/gravel/concrete hedef sınıflarıdır; sand/grass/mulch/void bilinmeyen olarak değerlendirmeden çıkarılır. Bu sınıf politikası gerçek sürülebilirlik ölçümü değildir.

İlk hava bağlam modeli Potsdam `2_11` ve `3_11` karolarındaki 98 yama ile eğitildi, `4_11` üzerindeki 49 yamada seçildi. `5_11` üzerindeki 49 yama önceki çalışmalarda da değerlendirilmiş olduğundan yeni bağımsız test olarak sunulmaz. Ek geliştirme deneyinde önceden incelenmiş Kaggle verisinin her dört örneğinden biri kullanıldı; toplam geliştirme sayısı 198 oldu. Kaggle kaydı açıkça geliştirme olarak yeniden ayrıldı. Bu deney için Kaggle sonuçları bağımsız test sayılmaz. Bu ilk yöntemler için fazladan veri kabul koşulunu sağlamadı; başarısız sonuçlar korunur. Kabul edilmiş profil bu modellerden dışa aktarılmadı.

Yer verisindeki başarı hava görüntüsüne taşınmış kabul edilmez. Bu eksikliği gidermek için daha sonra yoğun hava bölümleme modeli geliştirildi, ek Potsdam karoları ve AGT-CV doğal arazi drone kayıtlarıyla ayrı deneyler yapıldı. Yeni modellerin kabul sonuçları ve gerçek DSM zinciri [hava doğrulama belgesindedir](HAVA_DOGRULAMA.md). İlk başarısız modellerin sonuçları yeni yöntemlerle değiştirilmedi.

## Tekrar üretim

Bağlam özellikleri için [PyTorch ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) sınıflandırma ağırlıkları dondurulmuş katmanlarda kullanılır. Bu, hazır bir rover geçilebilirlik modeli değildir. Ağırlık ve veri dosyaları kaynak paketine dahil değildir.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-context.txt -r requirements-data.txt
.\.venv\Scripts\python.exe scripts/download_context_encoder.py
.\.venv\Scripts\python.exe scripts/download_rugd_sample.py --split-config configs/rugd_training_protocol.json --output-dir data/datasets/rugd_split
.\.venv\Scripts\python.exe scripts/download_rugd_sample.py --sequences trail-13 trail-15 --frames-per-sequence 8 --output-dir data/datasets/rugd_fresh_context
.\.venv\Scripts\python.exe scripts/train_context_surface.py --manifest data/datasets/rugd_split/manifest.json --domain ground --external-test-manifest data/datasets/rugd_fresh_context/manifest.json --output-dir outputs/context_ground
.\.venv\Scripts\python.exe scripts/export_context_config.py --study outputs/context_ground --output configs/surface_context_ground.json
```

Komutlar temiz çıktı klasörleriyle çalıştırılır. `plan.json`, eğitim kaydı, `selection.json` ve `test.json` korunur. Seçim dosyası test okunmadan önce yazılır; test kaydı seçim SHA-256 değerini içerir. Eşik/model/kodlayıcı değiştiğinde önceki test o kayıtla eşleşmez. Eğitim parametreleri ve sabit rastgelelik kaydedilir; farklı bağımlılık sürümleri birebir aynı ikili model özetini garanti etmez.

Gerçek yer görüntüsünde örnek analiz:

```powershell
.\.venv\Scripts\python.exe main.py data/datasets/rugd_fresh_context/images/trail-13_00096.png --surface --config configs/surface_context_ground.json --score --output-dir outputs/real_natural_image_demo
```

Görsel olarak uygun aday bulunmaması geçerli sonuçtur. Bu komut yükseklik/ölçek olmadan metre tabanlı Husky uygunluğu iddia etmez.

Kritik durumun dosya özetleri ve metriklerle kontrolü:

```powershell
.\.venv\Scripts\python.exe scripts/assess_readiness.py --output-dir outputs/critical_completion_aerial
```

Komut yeni birleşik hava modelini değerlendirir. Doğrulama/test dosya özetleri veya kalite koşulları uyuşmazsa çıkış kodu 1 döndürür. Yalnız referans ve veri üzerinden yazılım doğrulaması raporlanır; fiziksel saha testi ve yarışma onayı false kalır. İlk hava modellerinin başarısız kayıtları ayrıca korunur.

Yerel görsel kayıtlar: `outputs/context_ground_review/report.html`, `outputs/husky_checked_demo/routing/report.html`, `outputs/critical_completion_aerial/report.html`.
