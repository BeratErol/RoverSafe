# Kod rehberi: hangi dosya ne yapar?

Bu belge sunumda "kodda şurası ne yapıyor?" sorusuna hızlı cevap vermek için hazırlandı. Dosyalar akış sırasıyla anlatılır. Satır sayıları yaklaşıktır.

## 1. Ana akış: bir görüntüden öneriye

Tek bir kuşbakışı görüntü (ya da video karesi) şu adımlardan geçer. Hepsini `pipeline.py` içindeki `process_frame()` sırayla çağırır.

```
Görüntü → ön işleme → arazi analizi → (nesne / gölge / gökyüzü maskeleri) → aday bölgeler → puanlama → öneri
```

| Adım | Dosya ve fonksiyon | Ne yapar | Sorulursa söylenecek kısa cevap |
| --- | --- | --- | --- |
| 1 | `preprocessing.py` → `preprocess_image()` | Gri seviyeye çevirir, Gauss/median filtreyle gürültüyü azaltır, isteğe bağlı CLAHE ile kontrastı artırır | "Kenar analizinden önce gürültüyü bastırıyoruz; yoksa her kum tanesi kenar çıkar." |
| 2 | `terrain_analysis.py` → `analyze_terrain()` | Canny/Sobel kenarları, 25×25 pencerede kenar yoğunluğu ve yerel varyans (doku) haritası üretir | "Kaya ve krater kenarı çok kenar ve yüksek varyans demek; düz kum az kenar ve düşük varyans." |
| 3a | `obstacle_detection.py` → `YOLOObstacleDetector.detect()` | YOLO11n ile insan, araç gibi nesneleri bulur, etrafına pay ekleyip maske yapar | "Hazır eğitilmiş YOLO; Mars'ta nesne yok ama Dünya fotoğrafında otobüs gibi engelleri dışlıyor." |
| 3b | `sky_guard.py` → `detect_shadow()`, `detect_sky()` | Çok karanlık gölgeleri (aydınlık zeminin %50'sinden koyu) ve eğik karede üst kenara bağlı gökyüzünü dışlar | "Gölgenin altındaki zemin görünmez, düz sanılmasın diye eleniyor." |
| 3c | `surface_classification.py`, `dense_surface.py` | İsteğe bağlı öğrenilmiş zemin modeli (aşağıda Bölüm 3) | "Derin öğrenme modeli zemin türünü tahmin eder, uygun olmayan zemini maskeler." |
| 4 | `segmentation.py` → `extract_candidates()`, `find_valid_centers()` | Eşik + morfolojik açma ile temiz alan maskesi; bağlı bileşenler; rover + pay kutusunun **tamamen** sığdığı merkezleri integral görüntüyle bulur | "Integral görüntüyle her konumda kutunun içindeki uygun piksel sayısını O(1)'de sayıyoruz." |
| 5 | `landing_score.py` → `score_landing()` | Her geçerli merkeze puan: kenar (0,3) + doku (0,3) + engele uzaklık (0,3) + alan büyüklüğü (0,1) | "Puan 0–1 arası; ağırlıklar sabit, sahneye göre normalleştirme yok. Eşik 0,5." |
| 6 | `risk_overlay.py` → `top_candidates()`, `render_risk()` | Birbiriyle çakışmayan en iyi 3 aday ve renkli eleme katmanı | "Kırmızı pürüzlü, mor gölge, sarı dar alan." |
| — | `ground_scale.py` → `GroundScale` | Metre/piksel biliniyorsa rover 0,99 × 0,67 m, 0,20 m güvenlik payı ve bırakma hatası payını piksele çevirir | "Ingenuity'de 3,6 mrad/piksel × 10 m ≈ 3,6 cm/piksel." |

## 2. Video

| Dosya | Ne yapar |
| --- | --- |
| `temporal_consensus.py` | Ardışık kareleri ORB öznitelikleri + RANSAC homografisiyle hizalar. Öneri 3 analizde aynı yerde görülürse **onaylı** olur; 2 analizden fazla desteksiz kalırsa düşer. Mantıksız hizalamalar (ölçek, kayma, perspektif sınırları) reddedilir. |
| `live_analysis.py` | Video oynarken saniyede N kez analiz yapar, aradaki karelerde kutuyu kamera hareketine göre taşır, video sonunda en iyi 5 onaylı örneği seçer (`highlights`). |
| `video.py` | Komut satırında videoyu kare kare işleyip `annotated.avi`, `frames.jsonl` ve özet yazar. |

## 3. Derin öğrenme modeli (zemin bölümleme)

| Dosya | Ne yapar |
| --- | --- |
| `context_features.py` → `ContextEncoder` | ImageNet'te eğitilmiş ResNet-18'i **dondurur** (ağırlıkları değişmez). `layer2` (128 kanal) ve `layer3` (256 kanal) çıktılarını alır, 35 yerel renk/doku özelliğiyle birleştirir: piksel başına **419 özellik**. |
| `dense_surface.py` → `make_head()` | Eğitilen kısım: 1×1 evrişim (419→64) → ReLU → 3×3 evrişim (64→32) → ReLU → 1×1 evrişim (32→2). Yaklaşık 45 bin parametre. Çıktı: "hedef zemin" ve "risk" olasılığı. |
| `scripts/train_dense_mixed.py` | Kentsel (Potsdam) ve doğal (AGT-CV) geliştirme verisiyle eğitim. AdamW (lr 0,001), sınıf ağırlıklı çapraz entropi, yatay/dikey çevirme. Her epoch sonunda doğrulamada eşik seçilir; en iyi epoch kaydedilir. 30 epoch eğitildi; en iyi sonuç 21. epoch'ta geldi, sonrasında aşırı öğrenme başladı. |
| `scripts/freeze_aerial_selection.py` | Seçilen modeli ve eşiği **testten önce** dondurur. |
| `scripts/evaluate_aerial_external.py` | Ayrı tutulmuş doğal arazi test sekansında (AGT-CV Riverbank) precision/recall/IoU ölçer. |

Kabul koşulu: doğrulamada iki alanın her birinde ve testte precision ≥ 0,80 ve recall ≥ 0,40.

## 4. Metre tabanlı mod (yükseklik verisiyle)

| Dosya | Ne yapar |
| --- | --- |
| `elevation_analysis.py` | DEM'den eğim, düzlemden sapma (pürüzlülük) ve 3×3 basamak yüksekliği hesaplar. |
| `rover_profile.py` | Rover ölçüleri ve sınırları (Husky A200: 0,67 × 0,99 m; 10° eğim, 0,02 m pürüzlülük, 0,05 m basamak). |
| `start_site_selection.py` | Ayak izinin tamamen güvenli hücrelere oturduğu başlangıç noktasını seçer ve A* ile çıkışa rota arar. |
| `route_cost.py` | Rota için arazi maliyeti (eğim, pürüzlülük, engele yakınlık). |
| `start_area_cli.py`, `geospatial_io.py`, `start_area_export.py` | Manifest okuma, GeoTIFF/GeoJSON yazma ve dosya özetleri. |
| `scripts/evaluate_cinder_lake.py` | Görüntüden yapılan önerileri Cinder Lake DEM'inden çıkarılan güvenli hücre haritasıyla doğrular. |

## 5. Arayüz ve veri hazırlığı

| Dosya | Ne yapar |
| --- | --- |
| `demo_app.py` | Streamlit arayüzü: "Canlı video (Mars)", "Fotoğraf analizi (Mars benzeri)", "Dünya örneği" ve "Derin öğrenme". İki fotoğraf sekmesi aynı `photo_tab` fonksiyonunu farklı örnek klasörüyle (`PHOTO_SETS`) kullanır. `comparison_tab` klasik yöntemle eğitilmiş modeli yan yana çalıştırır. |
| `scripts/download_ingenuity_navcam.py` | NASA ham görüntü servisinden Ingenuity 6. uçuş karelerini indirip videoya çevirir. |
| `scripts/download_cinder_lake.py` | Cinder Lake yükseklik modelinden kullanılan 180 m'lik kesiti indirir. |
| `scripts/prepare_demo_samples.py` | Dünya ve Potsdam örneklerini indirilen veri setlerinden hazırlar. |
| `scripts/prepare_mars_demo.py` | İniş karelerini çıkarır, Mars örnek görüntülerini üretir. |
| `scripts/prepare_cinder_lake_mission.py` | Cinder Lake DEM'inden metre tabanlı görev girdisi hazırlar. |
| `main.py` | Komut satırı girişi (görüntü, video, `start-area`). |

## 6. Destek ve araştırma dosyaları

`scripts/` altındaki diğer dosyalar veri indirme (AeroScapes, Kaggle, AGT-CV, Potsdam, RUGD), eski model denemeleri (`train_surface.py`, `train_potsdam_surface.py`, `train_context_surface.py`), karşılaştırma ve teslim raporu üretimi içindir. Sunumdaki akışın parçası değildir; model eğitiminin yeniden üretilebilmesi için tutulur. `tests/` altındaki testler her modülün beklenen davranışını kontrol eder.

## 7. Sık sorulabilecek sorular

- **Neden derin öğrenmeyi tek başına kullanmadınız?** Mars için etiketli veri yok. Klasik kenar/doku analizi etiket gerektirmez ve açıklanabilir. Derin öğrenme modeli Dünya verisinde zemin ayrımı için eğitildi ve isteğe bağlı bir filtre olarak eklendi.
- **Puan neden 0,99 gibi hep yüksek?** Puan yalnız geçerli (rover + payın tamamen sığdığı) merkezlerde hesaplanır; bu merkezler zaten temiz alandadır. Asıl eleme, puandan önce aday maskesinde yapılır.
- **Kare kare öneri neden zıplamıyor?** Zamansal uzlaşı: öneri 3 analizde desteklenmeden onaylanmaz ve tek karelik sapmalar onaylı öneriyi değiştirmez.
- **Görüntüden eğim ölçülebilir mi?** Hayır. Hafif eğimler görüntüde zor görünür; bu yüzden metre tabanlı modda DEM kullanılır ve Cinder Lake testinde bu ayrıca ölçüldü.
