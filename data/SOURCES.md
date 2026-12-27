# Veri kaynakları

| Kaynak | Kullanım |
| --- | --- |
| [AeroScapes](https://github.com/ishann/aeroscapes) | Hava görüntüleri ve yüzey sınıflandırma maskeleri |
| [Kaggle Drone Dataset](https://www.kaggle.com/datasets/santurini/semantic-segmentation-drone-dataset) | Görüntü ve maskelerle yöntem karşılaştırması |
| [ISPRS Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx) | Eşleşen ortofoto, yükseklik haritası ve sınıf etiketleri |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | Önceden eğitilmiş nesne tespit modeli |
| [RUGD](https://rugd.vision/) | Doğal arazide yer kamerası görüntüleri ve semantik etiketler |
| [AGT-CV / Drexel University](https://www.cs.drexel.edu/imaple/AGT-CV/) | Doğal arazide drone görüntüleri ve COCO etiketleri; ayrı kayıt sekanslarında geliştirme/doğrulama/test |
| [NASA Mars 2020 ham görüntüleri, Ingenuity HELI_NAV](https://mars.nasa.gov/mars2020/multimedia/raw-images/) | Mars'ta uçan helikopterin aşağı bakan navigasyon kamerası; kamu malı; Mars videosu |
| [USGS Cinder Lake Crater Field UAS DEM](https://www.usgs.gov/data/cinder-lake-crater-field-uncrewed-aerial-system-derived-digital-elevation-models-2023-and-2024) | Gezegen yüzeyi analog sahasının yaklaşık 2 cm İHA DEM'i; CC0; doi:10.5066/P13W5FTZ; arayüzdeki Mars benzeri örnekler |

Potsdam verisinin kaynak atfı ISPRS / BSF Swissphoto'dur. AeroScapes indirme araçları [Hugging Face aynasını](https://huggingface.co/datasets/dronefreak/Aeroscapes) kullanır; özgün kaynak bağlantısı manifestlere kaydedilir. Her kaynağın kullanım koşulları kendi sayfasında yer alır.

## Veri hazırlama

- `scripts/prepare_mars_demo.py`: iniş kareleri çıkarılmış Mars videosu ve `data/samples/mars/` örnekleri (kaynaklar `data/samples/mars/sources.json` içinde)
- `scripts/download_cinder_lake.py`: Cinder Lake yükseklik modelinden kullanılan 180 × 180 m kesit
- `scripts/prepare_demo_samples.py`: arayüzün "Dünya örneği" (AGT-CV dış test kaydından 6, Kaggle Drone'dan 3, AeroScapes'ten 1 görüntü) ve "Derin öğrenme" (Potsdam 6_11 karosundan 5 kesit) örnekleri; kaynaklar `data/samples/earth/sources.json` ve `data/samples/potsdam/sources.json` içinde
- `scripts/download_aeroscapes.py`: küçük AeroScapes alt kümesi
- `scripts/download_aeroscapes_full.py`: AeroScapes veri hazırlığı
- `scripts/download_kaggle_drone.py`: Kaggle görüntü ve maskeleri
- `scripts/download_potsdam_sample.py`: Potsdam örnek karosu
- `scripts/download_potsdam_tiles.py`: seçilen Potsdam karoları
- `scripts/download_rugd_sample.py`: sabit ayna revizyonundan görüntü/etiket çiftleri ve sekans ayrımları
- `scripts/download_agt_cv.py`: resmî AGT-CV arşivinin RAR5 hızlı dizini ve doğrulanan tek üyeleri
- `scripts/prepare_agt_cv.py`: sabit sekans/kare seçimi, COCO çokgenleri, bilinmeyen ve engel önceliği

RUGD indirmesi `WilliamBonilla62/RUGD` adlı resmî olmayan Hugging Face aynasının `ee289541664a8346a869ef81eeca93a76f557120` revizyonunu kullanır. Dosya özetleri ve RGB etiket paleti kaydedilir. Bu veri yer kamerasındandır; drone veya metrik yükseklik verisi değildir. Ayrıntılı deney protokolü [model doğrulama belgesindedir](../docs/MODEL_DOGRULAMA.md).

Potsdam araçları resmî paylaşımın doğrudan arşiv bağlantısını `--archive-url` ile alır. Gerekli bağımlılıklar `requirements/data.txt` içindedir.

Görüntüler, videolar ve büyük raster dosyaları `data/datasets/`, `data/images/` ve `data/videos/` altında yerel olarak tutulur. Depoda kaynak bilgileri, manifestler, sentetik örnek ve küçük Mars örnekleri bulunur. Sınıf etiketleri, fiziksel geçilebilirlik ölçümü değildir.
