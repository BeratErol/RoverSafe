# RoverSafe

[Türkçe](#türkçe) | [English](#english)

## Türkçe

RoverSafe, ERC ve URC gibi rover yarışmalarındaki drone keşif görevlerinden esinlenerek, drone ve İHA görüntülerinden roverın bırakılacağı ve göreve başlayacağı uygun alanı Mars benzeri engebeli arazide belirleyen Python tabanlı bir arazi analiz uygulamasıdır. Görüntü özelliklerini, kullanılabilir alanı ve engelleri değerlendirerek aday bölgeleri sıralar ve sonuçları görselleştirir.

### Özellikler

- Görüntü ve kayıtlı video işleme
- Videoda kareler arası hizalama (ORB + RANSAC) ve birkaç karede doğrulanan kararlı öneri
- Eğik açılı karelerde gökyüzünü ve karanlık gölgeleri aday alanlardan çıkaran koruma
- Gerçek Mars verisi: Ingenuity helikopterinin aşağı bakan kamerası ve USGS Cinder Lake krater alanı 2 cm DEM'i
- Streamlit sunum arayüzü: canlı Mars videosu, Mars benzeri fotoğraf analizi, Dünya örnekleri ve klasik yöntemle eğitilmiş modeli karşılaştıran "Derin öğrenme" sekmesi
- Görüntü ölçeği (metre/piksel) biliniyorsa rover, güvenlik payı ve drone bırakma hatası payının metreyle aranması
- Elenen riskli alanların (pürüzlü/kayalık, gölge, nesne, dar alan) renkli gösterimi ve çakışmayan en iyi 3 aday
- Görüntüden yapılan önerinin Cinder Lake yükseklik verisiyle doğrulanması
- Gürültü azaltma, kontrast iyileştirme ve kenar/doku analizi
- Rover ayak izi ve çevre payına göre aday alan belirleme
- YOLO ile isteğe bağlı nesne tespiti
- Öğrenilmiş yüzey modeliyle zemin ayrımı
- Yükseklik haritasıyla eğim, pürüzlülük ve yerel yükseklik aralığı analizi
- İzinli bölgede alan seçimi veya sabit başlangıç noktasını değerlendirme
- Çıkış noktasına rota oluşturma
- Başlangıç–çıkış arasında asgari mesafe koşulu ve ayak izi üzerinden ret gerekçeleri
- En kısa veya arazi maliyetini dikkate alan rota seçimi
- GeoJSON ve GeoTIFF dışa aktarımı, girdi dosyalarının SHA-256 kayıtları
- İnternetsiz metre tabanlı demo ve 12 görev senaryosuyla doğrulama
- Aynı görevde farklı yöntemleri toplu karşılaştırma ve ayak izi/rota etiket analizi
- Yapılandırılabilir parametreler ve yöntem karşılaştırmaları

RGB görüntüler görsel ön eleme için kullanılır. Metre tabanlı değerlendirme, görüntüyle aynı ızgarada yükseklik verisi gerektirir. Rover boyutları ve hareket sınırları ayarlardan belirlenir.

Yayımlanmış Husky A200 boyutları için referans profil bulunur. Hareket sınırları proje varsayımlarıdır. Yer kamerası bağlam modeli ayrı sekanslarda, yoğun hava modeli ayrı Potsdam karosunda test edildi. Doğal arazi hava değerlendirmesinde AGT-CV kayıtları kullanılır. Başarı kapsamı ve kabul sonuçları doğrulama belgelerinde ayrı gösterilir. Fiziksel saha doğrulaması yapılmadı. Yarışma görevi ve sürümü denetlenir; bu denetim organizatör onayı değildir.

### Kurulum

Python 3.12 ile:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Hızlı başlangıç

Yapay deneme görüntüsünü üretip analiz etmek için:

```powershell
.\.venv\Scripts\python.exe scripts/create_sample.py
.\.venv\Scripts\python.exe main.py data/samples/synthetic_terrain.png --score --output-dir outputs/demo
```

Sonuçlar `outputs/demo/` klasörüne kaydedilir.

Metre tabanlı örnek için (model veya veri indirmeden):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/geospatial.txt
.\.venv\Scripts\python.exe scripts/create_start_area_sample.py --output-dir outputs/sample_inputs
.\.venv\Scripts\python.exe main.py start-area --manifest outputs/sample_inputs/manifest.json --output-dir outputs/sample_result
```

Bu örnek sentetiktir. Gerçek arazi algılama başarısını ölçmez.

Rota yöntemlerini karşılaştıran ve 12 kabul senaryosunu çalıştıran tam demo:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --output-dir outputs/complete_demo
```

Görsel rapor `outputs/complete_demo/routing/report.html` yolundadır.

Sunum arayüzü:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/app.txt
.\.venv\Scripts\python.exe -m streamlit run demo_app.py
```

### Veri seti

Projede kendi topladığım bir veri seti yoktur. Bütün görüntüler internetteki açık kaynaklardan alındı. Veri setleri bu pakete ve depoya eklenmedi, aşağıdaki bağlantılardan indirilir.

| Veri seti | İçerik | Projede kullanımı | Bağlantı |
| --- | --- | --- | --- |
| NASA Ingenuity (Mars 2020, HELI_NAV) | Mars helikopterinin 6. uçuşunda (sol 91) aşağı bakan kameranın çektiği 106 gri kare, 640×480 | Canlı Mars videosu (100 kare, 25 s) ve 6 fotoğraf | <https://mars.nasa.gov/mars2020/multimedia/raw-images/> |
| USGS Cinder Lake Crater Field DEM | Arizona'daki kraterli analog sahanın yaklaşık 2 cm çözünürlüklü yükseklik modeli, 180 × 180 m kesit | 6 Mars tonlu görüntü ve önerilerin yükseklikle doğrulanması (25 parça) | <https://doi.org/10.5066/P13W5FTZ> |
| AGT-CV (Drexel University) | Doğal arazide drone görüntüleri ve zemin etiketleri | Model eğitimi (32), doğrulama (16), test (16) ve 6 Dünya örneği | <https://www.cs.drexel.edu/imaple/AGT-CV/> |
| ISPRS Potsdam | Potsdam şehrinin 5 cm çözünürlüklü hava görüntüleri ve sınıf etiketleri | Model eğitimi (196 parça), doğrulama (49 parça) ve 5 karşılaştırma örneği (ayrı 6_11 karosu) | <https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx> |
| Kaggle Semantic Segmentation Drone Dataset | Alçaktan çekilmiş drone görüntüleri | Arayüzde 3 Dünya örneği | <https://www.kaggle.com/datasets/santurini/semantic-segmentation-drone-dataset> |
| AeroScapes | Alçaktan çekilmiş drone görüntüleri ve etiketleri | Arayüzde 1 Dünya örneği, eski model denemeleri | <https://github.com/ishann/aeroscapes> |
| RUGD | Doğal arazide yer kamerası görüntüleri | Yalnız ek model denemesi, arayüzde kullanılmaz | <https://rugd.vision/> |

Mars videosu ve Mars tonlu Cinder Lake görüntüleri yeni bir veri seti değildir. Yukarıdaki NASA ve USGS verilerinden `scripts/prepare_mars_demo.py` ile üretilir. Her örneğin kaynağı `data/samples/*/sources.json` dosyalarında yazar. `data/samples/synthetic_terrain.png` ise `scripts/create_sample.py` ile üretilen yapay bir deneme görüntüsüdür, eğitimde veya ölçümde kullanılmaz.

Arayüzün bütün örneklerini hazırlamak için (internet gerekir):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/app.txt -r requirements/context.txt -r requirements/yolo.txt -r requirements/data.txt
.\.venv\Scripts\python.exe scripts/download_ingenuity_navcam.py --sol 91
.\.venv\Scripts\python.exe scripts/download_cinder_lake.py
.\.venv\Scripts\python.exe scripts/prepare_mars_demo.py
.\.venv\Scripts\python.exe scripts/evaluate_cinder_lake.py
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split external_test
.\.venv\Scripts\python.exe scripts/download_kaggle_drone.py
.\.venv\Scripts\python.exe scripts/download_aeroscapes_full.py
.\.venv\Scripts\python.exe scripts/download_potsdam_tiles.py --archive-url "<ISPRS>" --tiles 6_11
.\.venv\Scripts\python.exe scripts/prepare_demo_samples.py
.\.venv\Scripts\python.exe scripts/download_yolo_model.py
```

`<ISPRS>` yerine ISPRS sayfasındaki Potsdam arşivinin indirme bağlantısı yazılır. İndirilemeyen veri setinin örnekleri atlanır, arayüzün diğer bölümleri çalışır. "Derin öğrenme" sekmesi için eğitilmiş model de gerekir, eğitim adımları [model eğitimi belgesindedir](docs/MODEL_EGITIMI.md).

### Proje yapısı

| Dosya veya klasör | İçerik |
| --- | --- |
| `main.py` | Komut satırı girişi |
| `demo_app.py` | Sunum arayüzü |
| `roversafe/` | Projenin bütün işlem modülleri, ana akış `pipeline.py` |
| `configs/` | İşlem ve deney ayarları |
| `data/` | Örnek görüntü, veri kaynakları ve manifestler |
| `models/` | Model açıklamaları ve eğitim kayıtları |
| `scripts/` | Veri hazırlama, eğitim ve deney araçları |
| `tests/` | Otomatik testler |
| `requirements/` | İsteğe bağlı bölümlerin kütüphane listeleri (temel liste `requirements.txt`) |
| `outputs/` | Çalıştırma çıktıları |

### Dokümantasyon

- [Kullanım ve çalışma seçenekleri](docs/KULLANIM.md)
- [Açık rover projeleri ve tasarım kararları](docs/ARASTIRMA_VE_TASARIM.md)
- [Veri kaynakları](data/SOURCES.md)
- [Modeller](models/README.md)
- [Model eğitimi ve yöntem karşılaştırması](docs/MODEL_EGITIMI.md)
- [Doğal arazi drone verisiyle değerlendirme](docs/DOGAL_ARAZI_DOGRULAMA.md)
- [Model doğrulama ve deney sonuçları](docs/MODEL_DOGRULAMA.md)
- [Yarışma kapsamı ve referans rover](docs/YARISMA_UYUMU.md)
- [Hava modeli ve gerçek veriyle uçtan uca doğrulama](docs/HAVA_DOGRULAMA.md)
- [Sonuç raporu ve performans ölçümleri](docs/SONUC_RAPORU.md)
- [Kod rehberi: hangi dosya ne yapar](docs/KOD_REHBERI.md)

Veri setleri, model ağırlıkları ve üretilen çıktılar depoya eklenmez.

---

## English

RoverSafe is a Python-based terrain analysis application that, inspired by drone scouting in rover competitions such as ERC and URC, identifies where a rover should be dropped to start its mission on rugged, Mars-like terrain using drone and UAV imagery. It evaluates image features, available space, and obstacles to rank candidate regions and visualize the results.

### Features

- Image and recorded video processing
- Frame-to-frame alignment (ORB + RANSAC) and a stable proposal confirmed over several frames in video
- Guards that remove sky in oblique frames and dark shadows from candidates
- Real Mars and analog data: Ingenuity helicopter nadir navigation camera and the USGS Cinder Lake crater field 2 cm DEM
- A Streamlit demo: live Mars video, Mars-like photo analysis, Earth samples, and a deep learning tab comparing the classic method with the trained model
- Metric search when the image scale (metres/pixel) is known: rover size, safety margin and drone drop-error margin
- Coloured display of rejected risky areas (rough/rocky, shadow, object, too narrow) and the top 3 non-overlapping candidates
- Validation of image-only proposals against the Cinder Lake elevation model
- Noise reduction, contrast enhancement, and edge/texture analysis
- Candidate region extraction based on rover footprint and clearance margin
- Optional object detection with YOLO
- Ground classification using a trained surface model
- Slope, roughness, and local height range analysis from elevation maps
- Site selection within an allowed region or assessment of a fixed starting point
- Route generation to an exit point
- Minimum start-to-exit separation and footprint-based rejection diagnostics
- Shortest-path or terrain-cost-aware routing
- GeoJSON and GeoTIFF export with SHA-256 input fingerprints
- An offline metric demo and verification across 12 mission scenarios
- Batch comparison of methods on matching missions with footprint and route label analysis
- Configurable parameters and method comparisons

RGB imagery is used for visual screening. Metric assessment requires elevation data aligned to the same grid as the image. Rover dimensions and mobility limits are configurable.

A reference profile uses published Husky A200 dimensions; mobility limits remain project assumptions. The ground-camera context model was tested on separate sequences, and the dense aerial model on a separate Potsdam tile. Natural-terrain aerial evaluation uses AGT-CV recordings. Validation documents report the scope and acceptance results separately. Physical field validation has not been performed. Competition task and version checks do not constitute organizer approval.

### Installation

Using Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Quick start

Generate and analyze the synthetic test image:

```powershell
.\.venv\Scripts\python.exe scripts/create_sample.py
.\.venv\Scripts\python.exe main.py data/samples/synthetic_terrain.png --score --output-dir outputs/demo
```

Results are saved to `outputs/demo/`.

Run the metric example without downloading models or datasets:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/geospatial.txt
.\.venv\Scripts\python.exe scripts/create_start_area_sample.py --output-dir outputs/sample_inputs
.\.venv\Scripts\python.exe main.py start-area --manifest outputs/sample_inputs/manifest.json --output-dir outputs/sample_result
```

This example is synthetic. It does not measure real terrain perception accuracy.

Run the complete demo to compare routing methods and execute 12 acceptance scenarios:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --output-dir outputs/complete_demo
```

The visual report is saved to `outputs/complete_demo/routing/report.html`.

Demo interface:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/app.txt
.\.venv\Scripts\python.exe -m streamlit run demo_app.py
```

### Dataset

I did not collect a dataset of my own. All imagery comes from public sources on the internet. The datasets are not included in this package or repository; download them from the links below.

| Dataset | Contents | Use in the project | Link |
| --- | --- | --- | --- |
| NASA Ingenuity (Mars 2020, HELI_NAV) | 106 greyscale 640×480 nadir frames from the Mars helicopter's flight 6 (sol 91) | Live Mars video (100 frames, 25 s) and 6 photos | <https://mars.nasa.gov/mars2020/multimedia/raw-images/> |
| USGS Cinder Lake Crater Field DEM | About 2 cm elevation model of a cratered analog site in Arizona, 180 × 180 m clip | 6 Mars-tinted images and elevation-based validation (25 tiles) | <https://doi.org/10.5066/P13W5FTZ> |
| AGT-CV (Drexel University) | Drone images of natural terrain with ground labels | Model training (32), validation (16), test (16) and 6 Earth samples | <https://www.cs.drexel.edu/imaple/AGT-CV/> |
| ISPRS Potsdam | 5 cm aerial imagery of the city of Potsdam with class labels | Model training (196 patches), validation (49 patches) and 5 comparison samples (separate tile 6_11) | <https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx> |
| Kaggle Semantic Segmentation Drone Dataset | Low-altitude drone images | 3 Earth samples in the demo | <https://www.kaggle.com/datasets/santurini/semantic-segmentation-drone-dataset> |
| AeroScapes | Low-altitude drone images with labels | 1 Earth sample in the demo, earlier model experiments | <https://github.com/ishann/aeroscapes> |
| RUGD | Ground-camera images of natural terrain | Additional model experiment only, not used in the demo | <https://rugd.vision/> |

The Mars video and the Mars-tinted Cinder Lake images are not a new dataset. `scripts/prepare_mars_demo.py` generates them from the NASA and USGS data above. The source of each sample is listed in `data/samples/*/sources.json`. `data/samples/synthetic_terrain.png` is an artificial test image generated by `scripts/create_sample.py`; it is not used for training or measurement.

To prepare every sample of the demo (requires internet access):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements/app.txt -r requirements/context.txt -r requirements/yolo.txt -r requirements/data.txt
.\.venv\Scripts\python.exe scripts/download_ingenuity_navcam.py --sol 91
.\.venv\Scripts\python.exe scripts/download_cinder_lake.py
.\.venv\Scripts\python.exe scripts/prepare_mars_demo.py
.\.venv\Scripts\python.exe scripts/evaluate_cinder_lake.py
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split external_test
.\.venv\Scripts\python.exe scripts/download_kaggle_drone.py
.\.venv\Scripts\python.exe scripts/download_aeroscapes_full.py
.\.venv\Scripts\python.exe scripts/download_potsdam_tiles.py --archive-url "<ISPRS>" --tiles 6_11
.\.venv\Scripts\python.exe scripts/prepare_demo_samples.py
.\.venv\Scripts\python.exe scripts/download_yolo_model.py
```

Replace `<ISPRS>` with the download link of the Potsdam archive from the ISPRS page. Samples of datasets that cannot be downloaded are skipped, and the other sections of the demo still work. The "Derin öğrenme" (deep learning) tab also needs the trained model; see [model training](docs/MODEL_EGITIMI.md) (Turkish).

### Project structure

| File or directory | Contents |
| --- | --- |
| `main.py` | Command-line entry point |
| `demo_app.py` | Demo interface |
| `roversafe/` | All processing modules; the main flow is `pipeline.py` |
| `configs/` | Processing and experiment settings |
| `data/` | Sample image, data sources, and manifests |
| `models/` | Model descriptions and training metadata |
| `scripts/` | Data preparation, training, and experiment tools |
| `tests/` | Automated tests |
| `requirements/` | Dependency lists for optional parts (the base list is `requirements.txt`) |
| `outputs/` | Generated outputs |

### Documentation

- [Usage and options (Turkish)](docs/KULLANIM.md)
- [Open rover projects and design decisions (Turkish)](docs/ARASTIRMA_VE_TASARIM.md)
- [Data sources (Turkish)](data/SOURCES.md)
- [Models (Turkish)](models/README.md)
- [Model training and method comparison (Turkish)](docs/MODEL_EGITIMI.md)
- [Natural-terrain aerial evaluation (Turkish)](docs/DOGAL_ARAZI_DOGRULAMA.md)
- [Model validation and experimental results (Turkish)](docs/MODEL_DOGRULAMA.md)
- [Competition scope and reference rover (Turkish)](docs/YARISMA_UYUMU.md)
- [Aerial models and real-data end-to-end validation (Turkish)](docs/HAVA_DOGRULAMA.md)
- [Results and performance measurements (Turkish)](docs/SONUC_RAPORU.md)
- [Code guide (Turkish)](docs/KOD_REHBERI.md)

Datasets, model weights, and generated outputs are not included in the repository.
