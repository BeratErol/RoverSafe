# Kullanım

Komutlar proje kökünden çalıştırılır. Örneklerde Windows sanal ortam yorumlayıcısı kullanılır. Linux ve macOS üzerinde karşılığı `.venv/bin/python` yoludur.

## Sunum arayüzü

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run demo_app.py
```

Arayüz Mars senaryosuna odaklanır; dört sekmesi vardır:

1. **Canlı video (Mars):** Ingenuity 6. uçuş seyir videosu (`data/videos/ingenuity_mars_flight6.avi`) oynarken seçilen sıklıkta analiz yapılır. Yeşil kutu onaylı, sarı kutu henüz onaysız başlangıç alanıdır. Video bitince farklı bölümlerden en fazla 5 onaylı uygun alan örneği sayfada gösterilir. İstenirse başka bir kuşbakışı video yüklenebilir.
2. **Fotoğraf analizi (Mars benzeri):** `data/samples/mars/` içindeki gerçek Mars (Ingenuity) ve Mars analoğu (Cinder Lake) görüntüleri tek tek veya topluca analiz edilir; kendi görüntünüzü de yükleyebilirsiniz.
3. **Dünya örneği:** `data/samples/earth/` içindeki AGT-CV, Kaggle Drone ve AeroScapes görüntüleri. Yalnız klasik yöntem çalışır. Ölçek bilinmediği için rover kutusu piksel boyutuyla aranır.
4. **Derin öğrenme:** Eğitimde ve eşik seçiminde kullanılmayan Potsdam 6_11 karosundan seçilmiş 5 kesitte klasik yöntem ile klasik yöntem + eğitilmiş model yan yana gösterilir. "Tümünü analiz et" beş örneği birlikte işler. Eğitilmiş model yalnız bu sekmede kullanılır.

Arayüz verisi bir kez hazırlanır (internet gerekir):

```powershell
.\.venv\Scripts\python.exe scripts/download_ingenuity_navcam.py --sol 91
.\.venv\Scripts\python.exe scripts/download_cinder_lake.py
.\.venv\Scripts\python.exe scripts/prepare_mars_demo.py
.\.venv\Scripts\python.exe scripts/prepare_demo_samples.py
```

`prepare_demo_samples.py`, Dünya ve Potsdam örneklerini `data/datasets/` altına indirilmiş veri setlerinden keser; bağlantılar ve indirme adımları [README](../README.md) içindeki "Veri seti" bölümündedir.

**Ölçek ve bırakma payı.** Örneklerin metre/piksel ölçeği `data/samples/mars/sources.json` ve video JSON'unda kayıtlıdır (Ingenuity ≈ 0,036; Cinder Lake 0,084). Ölçek biliniyorsa rover (0,99 × 0,67 m), 0,20 m güvenlik payı ve sabit 1 m bırakma hatası payı piksele çevrilir (`ground_scale.py`). Yüklenen görüntüde ölçek elle girilir; bilinmiyorsa varsayılan piksel boyutu kullanılır.

**Risk katmanı ve ilk 3 aday.** Fotoğraf sonucunda elenen alanlar renklidir: kırmızı pürüzlü/kenarlı (kaya, krater kenarı), mor gölge/gökyüzü, turuncu tespit edilen nesne, sarı düz ama dar alan. Numaralı kutular birbirinin bırakma alanıyla çakışmayan en iyi 3 adaydır (`risk_overlay.py`).

**Doğruluk kontrolü.** Fotoğraf bölümünün altındaki panel, aşağıdaki komutun sonucunu gösterir:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_cinder_lake.py
```

Çıktı `outputs/cinder_lake_validation/` altındadır (`summary.json`, `tiles.png` ve arayüzde yan yana gösterilen üç örnek çift).

`prepare_mars_demo.py`, videodan iniş karelerini sabit bir kuralla çıkarır (NASA görüntü kimliği `LUJ` ile biten seyir kareleri tutulur, `A0J` iniş kareleri atılır; 106 kareden 100'ü, 25 s). Cinder Lake DEM kesiti varsa ondan 6 kuşbakışı örnek üretir. Kenar çubuğunda yalnız YOLO seçeneği vardır; YOLO, `models/yolo11n.pt` ve `ultralytics` kuruluysa açık gelir. YOLO Dünya fotoğraflarıyla eğitildiği için Mars videosunda yanlış nesne bulabilir: videodaki 50 analizin YOLO kapalıyken 33'ü, açıkken 27'si onaylıdır. Arayüz komut satırıyla aynı karar kurallarını kullanır; yüklenen videolar `outputs/app_runs/` altına yazılır.

## Görüntü analizi

```powershell
.\.venv\Scripts\python.exe main.py data/images/arazi.jpg --score --output-dir outputs/image
```

Ön işleme seçenekleri:

```powershell
.\.venv\Scripts\python.exe main.py data/images/arazi.jpg --score --filter median --kernel-size 3 --clahe --output-dir outputs/filtered
```

JSON ayar dosyasıyla çalıştırma:

```powershell
.\.venv\Scripts\python.exe main.py data/images/arazi.jpg --config configs/default.json --score --output-dir outputs/configured
```

## Video analizi

```powershell
.\.venv\Scripts\python.exe main.py data/videos/arazi.mp4 --video --score --stride 2 --max-frames 100 --output-dir outputs/video
```

`--stride` kare örnekleme aralığını, `--max-frames` işlenecek en fazla kare sayısını belirler.

Her kare bağımsız puanlanır; buna ek olarak kararlı öneri hesaplanır. Ardışık kareler ORB öznitelikleri ve RANSAC homografisiyle hizalanır, önceki öneri yeni kareye taşınır. Öneri en az 3 karede aynı yerde desteklenirse `confirmed` olur; tek karelik sıçramalar onaylı öneriyi değiştirmez, 2 kareden uzun desteksizlik veya hizalama kaybı onayı düşürür. Dejenere hizalamalar (`implausible_motion`) kullanılmaz. `frames.jsonl` her kare için `consensus` kaydını, `video_summary.json` ise `temporal_consensus` özetini (onaylı kare oranı, öneri değişimi, kamera hareketi çıkarılmış ham/kararlı öneri kayması) içerir. Bu görüntü düzleminde kararlılaştırmadır; dünya koordinatında takip veya SLAM değildir.

Uygulama tepeden (nadir) drone görüntüsü için tasarlanmıştır. Eğik çekilmiş karelerde üst kenara bağlı geniş gökyüzü bölgesi aday alanlardan çıkarılır (`sky_guard.py`); kayıt `settings.json` içinde `sky_guard` alanındadır. Bu bir renk/konum kuralıdır, anlamsal model değildir.

Arayüzün canlı video bölümünde "Oynat ve analiz et" videoyu kendi hızında oynatır ve analizi seçilen sıklıkta (varsayılan saniyede 2) yapar; iki analiz arasında onaylı kutu kamera hareketine göre taşınır (`live_analysis.py`). Çok karanlık gölge alanları da aday dışıdır (`shadow_guard`).

Mars verisi (internet gerekir):

```powershell
.\.venv\Scripts\python.exe scripts/download_ingenuity_navcam.py --sol 91
.\.venv\Scripts\python.exe main.py data/videos/ingenuity_mars_navcam.avi --video --output-dir outputs/video_mars_ingenuity
```

Gezegen yüzeyi analog sahası DEM'i (USGS Cinder Lake, doi:10.5066/P13W5FTZ) indirildikten sonra:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_cinder_lake_mission.py --dem data/datasets/cinder_lake/<dem>.tif --center 454100 3907030 --size-m 40 --output-dir outputs/cinder_lake_inputs
.\.venv\Scripts\python.exe main.py start-area --manifest outputs/cinder_lake_inputs/manifest.json --output-dir outputs/cinder_lake_result
```

Doğal arazi demo videosu, eğitimde kullanılmayan AGT-CV dış test kaydından ardışık karelerle üretilir (internet gerekir, yaklaşık 110 MB):

```powershell
.\.venv\Scripts\python.exe scripts/create_agt_cv_video.py --start 400 --end 480 --step 2
.\.venv\Scripts\python.exe main.py data/videos/agt_cv_natural_demo.avi --video --output-dir outputs/video_natural_classic
.\.venv\Scripts\python.exe main.py data/videos/agt_cv_natural_demo.avi --video --surface --config configs/surface_dense_aerial.json --output-dir outputs/video_natural_model
```

## Nesne tespiti

YOLO bağımlılıklarını ve ağırlığını hazırlayın:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-yolo.txt
.\.venv\Scripts\python.exe scripts/download_yolo_model.py
.\.venv\Scripts\python.exe main.py data/images/arazi.jpg --obstacles --output-dir outputs/obstacles
```

Algılanan nesnelerin çevresindeki paylı bölgeler adaylardan çıkarılır.

## Yüzey modeli

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-surface.txt
.\.venv\Scripts\python.exe scripts/train_surface.py
.\.venv\Scripts\python.exe main.py data/images/arazi.jpg --surface --config configs/surface.json --output-dir outputs/surface
```

Eğitimden önce veri indirme araçlarıyla görüntü ve maskeleri hazırlayın. Model seçenekleri [model açıklamasında](../models/README.md) yer alır.

## Metre tabanlı başlangıç alanı analizi

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-geospatial.txt
.\.venv\Scripts\python.exe main.py start-area --manifest data/mission.json --output-dir outputs/start_area
```

Manifest; RGB görüntüsünü, yükseklik haritasını, izinli hareket alanını, başlangıç bölgesini, rover profilini ve görev noktalarını tanımlar. Rasterların boyut, CRS ve piksel dönüşümü eşleşmelidir. Yatay ve düşey değerler metre cinsinden kullanılır.

| Seçenek | İşlev |
| --- | --- |
| `select_within_zone` | İzinli başlangıç bölgesinden aday seçer |
| `assess_fixed_start` | Verilen başlangıç noktasını değiştirmeden değerlendirir |
| `ground_mode: reference` | Sağlanan zemin maskesini kullanır |
| `ground_mode: predicted` | Yerel yüzey modelinden zemin maskesi üretir |
| `elevation_quality.mode: nominal` | Yükseklik göstergelerini doğrudan kullanır |
| `elevation_quality.mode: bounded_error` | Sağlanan mutlak hata sınırıyla hesaplanan üst sınırları kullanır |

Rover profili en, boy, çevre payı, eğim ve yüzey sınırlarını içerir. Hata sınırı bir güven yüzdesi değildir. Kullanılan araca ve veriye göre ayarlanır.

### Potsdam örneği

Kaynak dosyaları hazırladıktan sonra:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_start_area_demo.py
.\.venv\Scripts\python.exe main.py start-area --manifest data/datasets/potsdam/start_demo/manifest.json --output-dir outputs/potsdam
```

Bu örnek, hazır zemin etiketlerini kullanır. Otomatik zemin ayrımı için `ground_mode: predicted` ve eğitilmiş bir yüzey modeli seçilir.

Metre tabanlı akış `result.json`, `selection.png`, `maps.npz`, `perception.npz`, `elevation_quality.npz`, `selection.geojson` ve `decision.tif` dosyalarını üretir. JSON çıktısı karar durumunu, seçilen noktayı, rotayı, kullanılan ayarları, girdi SHA-256 özetlerini ve nokta bazındaki eleme nedenlerini içerir. `best.route_min_clearance_m` rota üzerindeki en küçük açıklıktır; `required_motion_radius_m` gerekli rover yarıçapını verir.

GeoJSON WGS84 boylam/enlem sırasındadır. GeoTIFF kaynak CRS ve ızgarayı korur. `decision.tif` sınıfları: 0 dışlanan/bilinmeyen, 1 arazi koşullarını geçen, 2 geçerli başlangıç merkezi, 3 çıkışa erişebilen başlangıç merkezi. Bu sınıflar fiziksel güvenlik olasılığı değildir. PNG'nin sağında açıklama paneli vardır; küçük haritalar gösterim için büyütülür. JSON'daki piksel koordinatları ve NPZ/GeoTIFF ızgaraları özgün rastera aittir.

### Veri indirmeden metre tabanlı demo

```powershell
.\.venv\Scripts\python.exe scripts/create_start_area_sample.py --output-dir outputs/sample_inputs --scenario detour
.\.venv\Scripts\python.exe main.py start-area --manifest outputs/sample_inputs/manifest.json --output-dir outputs/sample_result
.\.venv\Scripts\python.exe scripts/verify_start_area.py --output-dir outputs/acceptance
```

Örnek üretimi ve toplu doğrulama için yeni veya boş bir klasör seçilir. Aynı örneğin analizini yeniden çalıştırmak mümkündür. Senaryo adları `scripts/create_start_area_sample.py --help` çıktısındadır. Doğrulama aracı JSON, CSV ve Markdown özetleri ile her senaryonun ayrı çıktılarını kaydeder; kontrol başarısızsa sıfırdan farklı çıkış kodu üretir. Reddedilmesi beklenen görevin reddedilmesi başarılı yazılım kontrolüdür; gerçek dünya performans puanı değildir.

### Karar durumları

| Durum | Anlam |
| --- | --- |
| `candidate_selected` | Bölgede çıkışa bağlanan aday seçildi |
| `fixed_start_accepted` | Verilen sabit nokta koşulları geçti |
| `fixed_start_rejected` | Sabit nokta uygun değil veya çıkışa bağlanamıyor |
| `no_reachable_candidate` | Başlangıç bölgesinde çıkışa bağlı aday yok |
| `exit_goal_required` | Görev çıkışı verilmemiş |
| `exit_goal_not_traversable` | Çıkış arazi veya rover açıklığı koşullarını geçmiyor |
| `route_not_found` | Rota üretilemedi |
| `analysis_failed` | Önceki çalışmanın çıktıları geçersizleştirildi; hata düzeltilmeli |

`point_checks` çıkış ve sabit noktanın hangi koşulları geçmediğini gösterir. `not_ground`, modelin bu pikseli hedef zemin sınıfı olarak kabul etmediği anlamına gelir. Yüksek puan zorunlu koşulları geçersiz kılamaz.

Windows üzerinde YOLO ayar klasörü yazılamıyorsa terminalde yazılabilir bir klasör tanımlanabilir:

```powershell
$env:YOLO_CONFIG_DIR = Join-Path (Get-Location) '.tmp/ultralytics'
```

## Toplu görev ve yöntem karşılaştırması

İnternetsiz örnek hazırladıktan sonra:

```powershell
.\.venv\Scripts\python.exe main.py start-batch --protocol configs/start_batch_example.json --output-dir outputs/sample_batch
```

Yeni bir protokolün en küçük biçimi:

```json
{
  "description": "Görev karşılaştırması",
  "cases": [
    {
      "id": "alan1_reference",
      "mission_id": "alan1",
      "method": "reference",
      "manifest": "alan1/reference.json",
      "reference_mask": "alan1/reference_mask.tif"
    },
    {
      "id": "alan1_model",
      "mission_id": "alan1",
      "method": "model",
      "manifest": "alan1/predicted.json",
      "reference_mask": "alan1/reference_mask.tif"
    }
  ]
}
```

Yollar protokol dosyasına göredir. Her `id` ve her `mission_id`/`method` çifti benzersiz olmalıdır. Aynı `mission_id` altındaki yöntemlerde RGB, yükseklik, hareket/başlangıç maskeleri, rover, görev noktaları ve yükseklik ayarları aynı olmalıdır. Bu kontrol uyumsuz görevlerin yöntem karşılaştırması gibi görünmesini engeller.

`reference_mask` isteğe bağlıdır; yalnız analiz bittikten sonra değerlendirme için okunur. Aynı görevde tüm yöntemler aynı değerlendirme maskesini kullanır. Tek bantlı rasterda 1 hedef semantik sınıfı, 0 hedef dışını gösterir; bilinmeyen pikseller rasterın **nodata** değeriyle belirtilir. Örneğin 255 nodata olabilir. Değerlendirme maskesi analizle aynı CRS, dönüşüm ve boyutta olmalıdır. Bu referans fiziksel emniyet doğrusu sayılmaz.

Çıktılar:

- Her görev için ayrı analiz klasörü ve `summary.json`, `summary.csv`, `summary.md`, `report.html`. HTML raporu internet gerektirmeden görselleri ve hata kayıtlarını gösterir.
- Bilinen etiketlerde havuzlanmış precision, recall ve IoU; bilinmeyenler hata sayılmaz ve ayrı sayılır.
- Önerilen ayak izi ile rota boyunca roverın kapladığı muhafazakâr dairesel zarfın hedef dışı ve bilinmeyen etiketlerle kesişimleri.
- Analiz/değerlendirme hata sayıları ve tamamlanan çalışma sayısına göre öneri oranı.
- `pairs` ve `paired_methods` içinde referansın önerdiği fakat yöntemin öneri vermediği görevler. İki yöntemin de öneri vermemesi otomatik başarı değildir.

Reddedilen görevler normal karar olarak raporlanır. Dosya/analiz/değerlendirme hataları saklanır, sonraki göreve devam edilir ve komut sıfırdan farklı çıkış koduyla sonlanır. Yapısal protokol hataları çalışma başlamadan reddedilir. Çıktı klasörü yeni veya boş olmalıdır.

Manifestler ve değerlendirme maskeleri toplu çıktı klasörünün dışında tutulmalıdır. Üretilen karar haritası kendi değerlendirme etiketi olarak kullanılamaz.

## Arazi maliyetine göre rota seçimi

Metre tabanlı görev manifestine aşağıdaki bölüm eklenebilir:

```json
"routing": {
  "mode": "terrain_cost",
  "terrain_weight": 4.0,
  "clearance_weight": 1.0
}
```

Varsayılan `mode: shortest` geometrik uzunluğu en aza indirir. `terrain_cost`, zorunlu koşulları geçen hücrelerde eğim/pürüzlülük/yerel yükseklik şiddetini ve engel yakınlığını da dikkate alır. Ağırlıklar 0–100 arasında sonlu sayılardır; saha kalibrasyonu değildir. İki ağırlık da sıfırsa geometrik mesafe maliyeti kalır. Başlangıç alanı sıralaması değişmez; rota seçilen noktadan hesaplanır.

JSON'daki `route_cost_m_equivalent` mesafe ağırlıklı sezgisel maliyettir; gerçek enerji veya emniyet olasılığı değildir. `route_max_terrain_risk` ve `route_mean_terrain_risk` aynı sezgisel arazi şiddetini özetler. Daha düşük maliyet daha kısa rota anlamına gelmez. Maliyet karşılaştırırken aynı ağırlıklar kullanılmalıdır.

`maps.npz` içinde `terrain_risk` ve `route_cost` haritaları bulunur. `traversability.tif`, kaynak CRS/ızgarada iki bant içerir: `terrain_severity` ve `cost_per_meter`; uygun hareket merkezleri dışındaki nodata değeri -9999'dur. Önceki `decision.tif` sınıfları değişmez.

Uçtan uca çevrimdışı demo:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --output-dir outputs/complete_demo
```

Komut sentetik bir pürüzlü yama hazırlar, aynı sabit başlangıç ve çıkış için iki rota yöntemini karşılaştırır ve 12 kabul senaryosunu çalıştırır. `routing/report.html` görsel karşılaştırmayı, `demo_result.json` maliyet farkını ve tamamlanma durumunu içerir. Yeni veya boş bir klasör kullanılır. Örnekteki 8/0 ağırlıkları pürüzlü yama etkisini göstermek için tanımlanmıştır; test verisinde en iyi parametre araması yapılmaz.

## Başlangıç ile çıkış arasında asgari mesafe

Metre tabanlı manifestin `mission` bölümüne `"min_start_exit_distance_m": 5.0` eklenebilir. Bir `exit_pixel` gerekir. Değer başlangıç ve çıkış arasındaki kuş uçuşu mesafenin alt sınırıdır; rota uzunluğunu eniyileyen bir hedef değildir. Varsayılan `0.0`, mevcut seçimi korur. Eğim, engel ve rover açıklığı koşulları değişmez. Koşulu sağlayan başlangıç bulunamazsa kısa rotaya dönülmez.

| Karar | Anlamı |
| --- | --- |
| `no_start_meets_exit_distance` | Çıkışa bağlı fiziksel adaylar var; hiçbiri mesafe koşulunu sağlamıyor. |
| `fixed_start_too_close_to_exit` | Sabit başlangıç fiziksel koşulları geçiyor ancak çıkışa fazla yakın. Nokta taşınmaz. |

`best.distance_to_exit_m` kuş uçuşu mesafeyi, `route_length_m` bulunan rotayı gösterir. `maps.npz` içindeki `reachable` fiziksel bağlantıyı korur; `eligible_start` ayrıca asgari mesafeyi uygular. Görseldeki yeşil alanlar ve `decision.tif` sınıf 3 uygun başlangıç merkezleridir.

`point_checks`, merkez pikselden ayrı olarak roverın dikdörtgen ayak izi ve muhafazakâr dairesel hareket zarfındaki başarısız koşulları, görüntü dışındaki hücreleri ve başlangıç bölgesi ihlallerini sayar. Aynı hücre birden fazla koşulu ihlal edebilir; sayılar toplanarak alan hesaplanmaz. Toplu HTML raporunda bu ayrıntılar açılabilir.

```powershell
.\.venv\Scripts\python.exe scripts/run_distance_study.py --output-dir outputs/distance_demo
.\.venv\Scripts\python.exe scripts/run_distance_study.py --source-protocol outputs/aerial_e2e_regions_inputs/study.json --output-dir outputs/distance_real_repeat
```

İlk komut sentetik örneği, ikincisi mevcut gerçek veri protokolündeki `west_road` görevini 0, 2, 5 ve 20 metre koşullarıyla çalıştırır. Kaynak veri ve modeller ikinci komuttan önce hazır olmalıdır. Her tekrar için yeni veya boş çıktı klasörü kullanılır. Kök `report.html` mesafeleri, `results/report.html` tüm görselleri gösterir. `--report-only` mevcut sonuçlardan yalnız mesafe raporunu yeniden üretir.

## Kaynak paketi

```powershell
.\.venv\Scripts\python.exe scripts/build_release.py --output outputs/RoverSafe-source.zip
```

Araç Git dosya listesini ve `.gitignore` politikasını kullanır; commit edilmemiş yeni kaynaklar da pakete alınır. Git deposu ve Git komutu gerekir. ZIP, her dosyanın SHA-256 özetini ve çalışma ağacının değişiklik durumunu `RELEASE_MANIFEST.json` içinde kaydeder. Mevcut ZIP üzerine yazılmaz. Sanal ortam, model ağırlıkları, büyük veriler ve üretilen sonuçlar pakete girmez. Paketi açtıktan sonra bağımlılıklar README'deki komutlarla kurulur.

## Son kurulum ve video kontrolü

```powershell
.\.venv\Scripts\python.exe scripts/verify_installation.py --output-dir outputs/install_repeat
.\.venv\Scripts\python.exe scripts/benchmark_video.py --input data/videos/aeroscapes_demo.avi --surface-config configs/surface_dense_aerial.json --output-dir outputs/video_repeat
```

Kurulum aracı mevcut Python ortamını sınar; temiz kurulum kanıtı için yeni bir sanal ortamda, bağımlılıklar kurulduktan sonra çalıştırılır. Kaynak paketi açılmışsa SHA-256 dosya listesi de denetlenir. Video hız aracı mevcut gerçek kayıt ister; isteğe bağlı model profili olmadan da çalışır. Ayrıntılı kurulum, ölçüm koşulları ve sonuçlar [sonuç raporundadır](SONUC_RAPORU.md).

Yerel bütün kanıtlar hazır olduğunda `scripts/build_delivery_report.py` bunları `outputs/delivery/report.html` içinde birleştirir. `--installation` ve `--tests` kayıt yollarını, `--output-dir` yeni çıktı klasörünü değiştirir. Diğer model, video ve mesafe kayıtlarının varsayılan yolları araç içinde tanımlıdır. Bu derleyici eksik deneyleri çalıştırmaz; eksik dosyada hata verir.

## Testler

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-surface.txt -r requirements-geospatial.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Bağımlılık sürümlerini sabitlemek için ilgili `requirements-*-lock.txt` dosyaları kullanılabilir. Çalıştırma seçeneklerinin tamamı için `main.py --help` ve `main.py start-area --help` komutlarına bakın.
