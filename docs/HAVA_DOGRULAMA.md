# Hava modeli ve gerçek veriyle doğrulama

## Ölçülen sonuçlar

Önceki renk/doku ve dondurulmuş bağlam modellerinin hava verisindeki kabul başarısızlığı korunur. Yeni `resnet18_dense_v4`, dondurulmuş ResNet18 özellikleri üzerinde eğitilen evrişimli bölümleme başlığıdır. Kentsel model altı sınıf, birleşik model zemin/hedef dışı olmak üzere iki sınıf öğrenir. Büyük görüntüler 512 piksel pencereler ve 64 piksel örtüşmeyle işlenir; örnekleme küresel 4 piksel ızgarasına hizalıdır.

| Aynı Potsdam test karosu üzerindeki yöntem | Precision | Recall | IoU |
| --- | ---: | ---: | ---: |
| Önceki bağlam modeli | %72,49 | %56,22 | %46,33 |
| Yoğun kentsel hava modeli | %89,76 | %54,58 | %51,38 |

İki yöntem aynı `6_11` karosundaki 49 pencerede, aynı 20 piksel kenar dışlamasıyla karşılaştırıldı. Yeni yöntemde mimari ve geliştirme verisi birlikte değişti; bu yalnız mimari etkisini ölçen bir deney değildir. Precision yükselirken recall bir miktar düştü. Çatı sınıfının yanlış kabul oranı %13,57'den %3,73'e indi; araç sınıfında %0,82'den %1,35'e çıktı. Hiçbir sınıfta hatasız algılama iddiası yoktur. Nesne algılama ayrıca çalıştırılır.

Birleşik hava modeli, tam çözünürlükte doğrulama ve üretimde kullanılan aynı pencereleme yoluyla seçildi:

| Bölüm | Precision | Recall | IoU |
| --- | ---: | ---: | ---: |
| Kentsel doğrulama | %81,11 | %43,81 | %39,75 |
| Doğal arazi doğrulama | %82,60 | %80,29 | %68,68 |
| Ayrı doğal arazi test sekansı | %87,86 | %53,65 | %49,94 |

Kabul koşulu doğrulamadaki **iki alan için ayrı ayrı** ve dış testte precision ≥ 0,80, recall ≥ 0,40'tır. Bir alanın yüksek puanı diğerini ortalamayla gizleyemez. Sınıf skoru fiziksel güvenlik olasılığı değildir.

## Veri ayrımı

- Kentsel geliştirme: Potsdam `2_11`, `3_11`, `4_10`, `5_10`, toplam 196 pencere. Doğrulama `4_11`, 49 pencere; ayrı test `6_11`, 49 pencere.
- Doğal geliştirme: [AGT-CV](https://www.cs.drexel.edu/imaple/AGT-CV/) Forest Road kayıt sekansından 32 drone görüntüsü. Doğrulama: Forest Trail sekansından 16 görüntü. Test: Riverbank sekansından 16 görüntü.
- Her doğal görüntü en uzun kenarı 960 piksel olacak şekilde hazırlanır. Eğitim/doğrulama ön seçiminde görüntü başına iki 512×512 pencere kullanılır. Böylece birleşik modelde 260 geliştirme penceresi bulunur. Son eşik, doğal doğrulama görüntülerinin tamamında ve kentsel doğrulama pencerelerinde yeniden ölçülerek testten önce dondurulur.
- Kareler, kanonik anotasyon listesinde ilk/son 20 kare çıkarılıp eşit indeks aralıklarıyla seçilir. Şema için incelenen ilk kare teste dahil değildir. Görüntü özetleri ve sekans kimlikleri bölümler arasında çakışamaz.
- Hedef sınıflar trail/gravel/concrete/asphalt; sky ve anotasyonsuz alanlar bilinmeyendir. Diğer etiketli sınıflar hedef dışıdır. Örtüşen engel etiketi zemin etiketine üstün gelir. Desteklenmeyen COCO kodlaması sessizce atlanmaz.

Testte Riverbank görüntüleri model veya eşik seçiminde kullanılmadı. Ayrı kayıt sekansı, ayrı coğrafi saha garantisi değildir; konum temelli saha bağımsızlığı doğrulanmış gibi sunulmaz. Aynı kaydın kareleri ilişkilidir. Etiketler yazarların SAM3 destekli anotasyonlarıdır; fiziksel sürülebilirlik ölçümleri değildir. Bilinmeyen alanlar precision/recall hesabına katılmaz; kapsam ve bilinmeyen kabul oranı test JSON kaydında ayrıca bulunur.

## Gerçek görüntü ve yükseklik zinciri

[ISPRS Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) eşleşen ortofoto ve DSM verisi 0,05 m ızgaradadır. Referans Husky A200 boyutları ve değişmeyen proje hareket sınırları kullanılır. AGT-CV alt kümesi aynı ızgarada drone DSM sağlamadığı için bu veriden yükseklik uydurulmaz; doğal arazi görüntü testi ile metrik test ayrı kanıtlardır.

Akış: RGB → otomatik zemin tahmini → isteğe bağlı YOLO → gerçek DSM arazi analizi → rover ayak izi → başlangıç alanı → A* rota → GeoJSON/GeoTIFF ve semantik değerlendirme. Referans etiketler tahmine girmez; yalnız karşılaştırma ve tahmin sonrası ölçüm içindir.

Kısıtlı başlangıç bölgeleri, tüm görüntünün başlangıca açık olduğu ayrı araştırma senaryosu ve sabit başlangıçlar ayrı protokollerdir. Çıkışlar ve rover sınırları sonuç almak için değiştirilmez. Bölge genişletilmiş örnek, kısıtlı görevde başarı olarak sayılmaz. Ret ve hata satırları raporda tutulur.

Kentsel modelle geniş bölge örneğindeki yol görevinde otomatik alan ve 0,45 m rota bulundu; önceki model çıkışı reddetti. Sabit başlangıç listesindeki dört noktadan biri 1,00 m rota ile kabul edildi, diğer üçü reddedildi. Kabul edilen örneklerde ayak izi ve rota zarfının hedef dışı/bilinmeyen etiket kesişimi sıfırdı. Bu kısa rota örnekleridir; uzun yarışma parkuru veya fiziksel saha testi değildir. Diğer görevlerde uygun olmayan çıkışlar öneri üretmeden reddedildi.

Birleşik model aynı kentsel çıkışlarda öneri üretmedi; bu sonuç `outputs/aerial_e2e_joint/` içinde korunur. Doğal görüntü başarısı kentsel görev başarısının garantisi değildir. Metre tabanlı gösterimde kentsel profil, doğal drone görüntü deneyinde birleşik profil kullanılır; otomatik alan türü seçicisi bulunmaz.

## Asgari başlangıç–çıkış mesafesi deneyi

Önceki kısa rota kayıtlarına ek olarak aynı `west_road` ortofoto/DSM, çıkış, Husky profili, model ve eşik korunarak dört görev gereksinimi çalıştırıldı. Bu, aynı kentsel örneğin yeniden değerlendirilmesidir; yeni bağımsız test veya yarışma sahası değildir.

| Asgari kuş uçuşu mesafe | Referans rota | Hava modeli + YOLO rotası |
| --- | --- | --- |
| 0 m | 0,30 m | 0,45 m |
| 2 m | 2,50 m | 3,60 m |
| 5 m | 7,30 m | 6,05 m |
| 20 m | Öneri yok | Öneri yok |

5 metre koşulunda model + YOLO başlangıcı çıkıştan kuş uçuşu 5,03 metre uzaktadır. Kabul edilen rotalarda etiketli hedef dışı zemin kesişimi sıfırdır; semantik etiket fiziksel sürüş emniyetini doğrulamaz. Önceki model dört gereksinimde de çıkışı reddetti. 20 metreyi karşılayacak aday bulunamayınca sistem daha kısa rotaya dönmedi. Toplam 16 analiz, girdiler ve ret tanıları `outputs/distance_real/report.html` ile `results/report.html` içinde saklanır. 6,05 metrelik bu örnek uzun yarışma parkuru doğrulaması sayılmaz.

## Tekrar üretim

Komutlar proje kökünde, yeni çıktı klasörleriyle çalıştırılır. Mevcut seçim/test kaydının üzerine yeniden eğitim yapılmaz. Kaynak veri, model ağırlıkları ve çıktılar Git deposuna dahil değildir.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-context.txt -r requirements-data.txt -r requirements-yolo.txt
.\.venv\Scripts\python.exe scripts/download_context_encoder.py
```

Potsdam'ın resmî indirme paylaşımından güncel doğrudan arşiv URL'si alınır; geçici URL/parola kaynak koduna kaydedilmez:

```powershell
.\.venv\Scripts\python.exe scripts/download_potsdam_tiles.py --archive-url "<resmi-arsiv-url>" --tiles 2_11 3_11 4_10 5_10 4_11 5_11 6_11 --dsm-tiles 5_11 6_11
.\.venv\Scripts\python.exe scripts/prepare_aerial_protocol.py
.\.venv\Scripts\python.exe scripts/train_dense_aerial.py --protocol outputs/dense_expanded_protocol.json --output-dir outputs/dense_aerial_full --epochs 24
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split development
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split validation
.\.venv\Scripts\python.exe scripts/train_dense_mixed.py --output-dir outputs/dense_aerial_joint --epochs 24
.\.venv\Scripts\python.exe scripts/freeze_aerial_selection.py --study outputs/dense_aerial_joint
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split external_test
.\.venv\Scripts\python.exe scripts/evaluate_aerial_external.py --study outputs/dense_aerial_joint --output-dir outputs/aerial_natural_external
.\.venv\Scripts\python.exe scripts/export_context_config.py --study outputs/dense_aerial_joint --output configs/surface_dense_aerial.json
```

AGT-CV indirmesi resmî üniversite arşivinden yalnız seçilen üyeleri alır. RAR5 Quick Open ve gerçek dosya başlıkları karşılaştırılır; CRC32 ve SHA-256 kaydedilir. Tam rosbag veya nokta bulutu arşivi indirilmez. Sıkıştırılmış tek üyeler için Windows'un RAR5 destekli `tar` aracı gerekir.

`plan.json`, `history.json`, `training.json`, `selection_grid4.json`, son `selection.json` ve `test.json` deney kaydıdır. Son seçim testten önce dondurulur; test kaydı seçim dosyasının SHA-256 değerine bağlıdır. Yerel bağımlılık sürümleri `outputs/aerial_runtime.json` içindedir.

Tek görüntüde birleşik model:

```powershell
.\.venv\Scripts\python.exe main.py data/datasets/agt_cv_split/external_test/images/drone_frame_000020.png --surface --config configs/surface_dense_aerial.json --score --output-dir outputs/aerial_image_demo
```

Bu RGB komutu metre tabanlı uygunluk iddia etmez. Gerçek DSM görev karşılaştırması:

```powershell
.\.venv\Scripts\python.exe scripts/download_yolo_model.py
.\.venv\Scripts\python.exe scripts/run_aerial_e2e.py
```

Bu komut kentsel modeli ve geniş başlangıç bölgesi protokolünü kullanır. RGB yol örnekleri `5_11` verisini ve DSM'sini gerektirir; bu karo geliştirme protokolüne eklenmez. `configs/potsdam_rgb_missions.json`, `configs/potsdam_region_missions.json` ve `configs/potsdam_fixed_start_points.json` farklı görev tanımlarını korur.

Yerel görsel raporlar:

- `outputs/aerial_urban_comparison/report.html`: aynı kentsel testte önceki/yeni model.
- `outputs/aerial_natural_external/report.html`: ayrı doğal arazi drone test sekansı.
- `outputs/aerial_e2e_regions/report.html`: geniş başlangıç bölgesinde kentsel model ve YOLO karşılaştırması.
- `outputs/aerial_fixed/report.html`: verilen sabit başlangıçların kabul/ret sonuçları.
- `outputs/critical_completion_aerial/report.html`: referans kapsamındaki kalite kontrolleri.
- `outputs/aerial_completion/report.html`: üç işin ölçümleri, alt raporlar ve açık sınırlar.
