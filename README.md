# RoverSafe

[TÃ¼rkÃ§e](#tÃ¼rkÃ§e) | [English](#english)

## TÃ¼rkÃ§e

RoverSafe, drone ve Ä°HA gÃ¶rÃ¼ntÃ¼lerinden rover iÃ§in uygun baÅŸlangÄ±Ã§ alanlarÄ± belirleyen Python tabanlÄ± bir arazi analiz uygulamasÄ±dÄ±r. GÃ¶rÃ¼ntÃ¼ Ã¶zelliklerini, kullanÄ±labilir alanÄ± ve engelleri deÄŸerlendirerek aday bÃ¶lgeleri sÄ±ralar ve sonuÃ§larÄ± gÃ¶rselleÅŸtirir.

### Ã–zellikler

- GÃ¶rÃ¼ntÃ¼ ve kayÄ±tlÄ± video iÅŸleme
- GÃ¼rÃ¼ltÃ¼ azaltma, kontrast iyileÅŸtirme ve kenar/doku analizi
- Rover ayak izi ve Ã§evre payÄ±na gÃ¶re aday alan belirleme
- YOLO ile isteÄŸe baÄŸlÄ± nesne tespiti
- Ã–ÄŸrenilmiÅŸ yÃ¼zey modeliyle zemin ayrÄ±mÄ±
- YÃ¼kseklik haritasÄ±yla eÄŸim, pÃ¼rÃ¼zlÃ¼lÃ¼k ve yerel yÃ¼kseklik aralÄ±ÄŸÄ± analizi
- Ä°zinli bÃ¶lgede alan seÃ§imi veya sabit baÅŸlangÄ±Ã§ noktasÄ±nÄ± deÄŸerlendirme
- Ã‡Ä±kÄ±ÅŸ noktasÄ±na rota oluÅŸturma
- BaÅŸlangÄ±Ã§â€“Ã§Ä±kÄ±ÅŸ arasÄ±nda asgari mesafe koÅŸulu ve ayak izi Ã¼zerinden ret gerekÃ§eleri
- En kÄ±sa veya arazi maliyetini dikkate alan rota seÃ§imi
- GeoJSON ve GeoTIFF dÄ±ÅŸa aktarÄ±mÄ±, girdi dosyalarÄ±nÄ±n SHA-256 kayÄ±tlarÄ±
- Ä°nternetsiz metre tabanlÄ± demo ve 12 gÃ¶rev senaryosuyla doÄŸrulama
- AynÄ± gÃ¶revde farklÄ± yÃ¶ntemleri toplu karÅŸÄ±laÅŸtÄ±rma ve ayak izi/rota etiket analizi
- YapÄ±landÄ±rÄ±labilir parametreler ve yÃ¶ntem karÅŸÄ±laÅŸtÄ±rmalarÄ±

RGB gÃ¶rÃ¼ntÃ¼ler gÃ¶rsel Ã¶n eleme iÃ§in kullanÄ±lÄ±r. Metre tabanlÄ± deÄŸerlendirme, gÃ¶rÃ¼ntÃ¼yle aynÄ± Ä±zgarada yÃ¼kseklik verisi gerektirir. Rover boyutlarÄ± ve hareket sÄ±nÄ±rlarÄ± ayarlardan belirlenir.

YayÄ±mlanmÄ±ÅŸ Husky A200 boyutlarÄ± iÃ§in referans profil bulunur. Hareket sÄ±nÄ±rlarÄ± proje varsayÄ±mlarÄ±dÄ±r. Yer kamerasÄ± baÄŸlam modeli ayrÄ± sekanslarda, yoÄŸun hava modeli ayrÄ± Potsdam karosunda test edildi. DoÄŸal arazi hava deÄŸerlendirmesinde AGT-CV kayÄ±tlarÄ± kullanÄ±lÄ±r. BaÅŸarÄ± kapsamÄ± ve kabul sonuÃ§larÄ± doÄŸrulama belgelerinde ayrÄ± gÃ¶sterilir. Fiziksel saha doÄŸrulamasÄ± yapÄ±lmadÄ±. YarÄ±ÅŸma gÃ¶revi ve sÃ¼rÃ¼mÃ¼ denetlenir; bu denetim organizatÃ¶r onayÄ± deÄŸildir.

### Kurulum

Python 3.12 ile:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### HÄ±zlÄ± baÅŸlangÄ±Ã§

Depodaki Ã¶rnek gÃ¶rÃ¼ntÃ¼yÃ¼ analiz etmek iÃ§in:

```powershell
.\.venv\Scripts\python.exe main.py data/samples/synthetic_terrain.png --score --output-dir outputs/demo
```

SonuÃ§lar `outputs/demo/` klasÃ¶rÃ¼ne kaydedilir.

Metre tabanlÄ± Ã¶rnek iÃ§in (model veya veri indirmeden):

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-geospatial.txt
.\.venv\Scripts\python.exe scripts/create_start_area_sample.py --output-dir outputs/sample_inputs
.\.venv\Scripts\python.exe main.py start-area --manifest outputs/sample_inputs/manifest.json --output-dir outputs/sample_result
```

Bu Ã¶rnek sentetiktir. GerÃ§ek arazi algÄ±lama baÅŸarÄ±sÄ±nÄ± Ã¶lÃ§mez.

Rota yÃ¶ntemlerini karÅŸÄ±laÅŸtÄ±ran ve 12 kabul senaryosunu Ã§alÄ±ÅŸtÄ±ran tam demo:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --output-dir outputs/complete_demo
```

GÃ¶rsel rapor `outputs/complete_demo/routing/report.html` yolundadÄ±r.

### Proje yapÄ±sÄ±

| KlasÃ¶r | Ä°Ã§erik |
| --- | --- |
| `configs/` | Ä°ÅŸlem ve deney ayarlarÄ± |
| `data/` | Ã–rnek gÃ¶rÃ¼ntÃ¼, veri kaynaklarÄ± ve manifestler |
| `models/` | Model aÃ§Ä±klamalarÄ± ve eÄŸitim kayÄ±tlarÄ± |
| `scripts/` | Veri hazÄ±rlama, eÄŸitim ve deney araÃ§larÄ± |
| `tests/` | Otomatik testler |
| `outputs/` | Ã‡alÄ±ÅŸtÄ±rma Ã§Ä±ktÄ±larÄ± |

### DokÃ¼mantasyon

- [KullanÄ±m ve Ã§alÄ±ÅŸma seÃ§enekleri](docs/KULLANIM.md)
- [GeliÅŸtirme planÄ± ve tamamlanma Ã¶lÃ§Ã¼tleri](docs/GELISTIRME_PLANI.md)
- [AÃ§Ä±k rover projeleri ve tasarÄ±m kararlarÄ±](docs/ARASTIRMA_VE_TASARIM.md)
- [Veri kaynaklarÄ±](data/SOURCES.md)
- [Modeller](models/README.md)
- [Model eğitimi ve yöntem karşılaştırması](docs/MODEL_EGITIMI.md)
- [Doğal arazi drone verisiyle değerlendirme](docs/DOGAL_ARAZI_DOGRULAMA.md)
- [Model doÄŸrulama ve deney sonuÃ§larÄ±](docs/MODEL_DOGRULAMA.md)
- [YarÄ±ÅŸma kapsamÄ± ve referans rover](docs/YARISMA_UYUMU.md)
- [Hava modeli ve gerÃ§ek veriyle uÃ§tan uca doÄŸrulama](docs/HAVA_DOGRULAMA.md)
- [SonuÃ§ raporu, performans ve teslim kontrolÃ¼](docs/SONUC_RAPORU.md)
- [Sunum metni ve demo akÄ±ÅŸÄ±](docs/SUNUM.md)

BÃ¼yÃ¼k veri dosyalarÄ±, model aÄŸÄ±rlÄ±klarÄ± ve Ã¼retilen Ã§Ä±ktÄ±lar depoya eklenmez.

---

## English

RoverSafe is a Python-based terrain analysis application that identifies suitable starting areas for rovers from drone and UAV imagery. It evaluates image features, available space, and obstacles to rank candidate regions and visualize the results.

### Features

- Image and recorded video processing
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

Analyze the sample image included in the repository:

```powershell
.\.venv\Scripts\python.exe main.py data/samples/synthetic_terrain.png --score --output-dir outputs/demo
```

Results are saved to `outputs/demo/`.

Run the metric example without downloading models or datasets:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-geospatial.txt
.\.venv\Scripts\python.exe scripts/create_start_area_sample.py --output-dir outputs/sample_inputs
.\.venv\Scripts\python.exe main.py start-area --manifest outputs/sample_inputs/manifest.json --output-dir outputs/sample_result
```

This example is synthetic. It does not measure real terrain perception accuracy.

Run the complete demo to compare routing methods and execute 12 acceptance scenarios:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --output-dir outputs/complete_demo
```

The visual report is saved to `outputs/complete_demo/routing/report.html`.

### Project structure

| Directory | Contents |
| --- | --- |
| `configs/` | Processing and experiment settings |
| `data/` | Sample image, data sources, and manifests |
| `models/` | Model descriptions and training metadata |
| `scripts/` | Data preparation, training, and experiment tools |
| `tests/` | Automated tests |
| `outputs/` | Generated outputs |

### Documentation

- [Usage and options (Turkish)](docs/KULLANIM.md)
- [Development plan and completion criteria (Turkish)](docs/GELISTIRME_PLANI.md)
- [Open rover projects and design decisions (Turkish)](docs/ARASTIRMA_VE_TASARIM.md)
- [Data sources (Turkish)](data/SOURCES.md)
- [Models (Turkish)](models/README.md)
- [Model training and method comparison (Turkish)](docs/MODEL_EGITIMI.md)
- [Natural-terrain aerial evaluation (Turkish)](docs/DOGAL_ARAZI_DOGRULAMA.md)
- [Model validation and experimental results (Turkish)](docs/MODEL_DOGRULAMA.md)
- [Competition scope and reference rover (Turkish)](docs/YARISMA_UYUMU.md)
- [Aerial models and real-data end-to-end validation (Turkish)](docs/HAVA_DOGRULAMA.md)
- [Results, performance and delivery checks (Turkish)](docs/SONUC_RAPORU.md)
- [Presentation notes and demo sequence (Turkish)](docs/SUNUM.md)

Large datasets, model weights, and generated outputs are not included in the repository.
