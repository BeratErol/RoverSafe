# Kod rehberi: hangi dosya ne yapar?

Projedeki dosyalar ve görevleri, işlem sırasıyla.

## 1. Ana akış: bir görüntüden öneriye

Tek bir kuşbakışı görüntü (ya da video karesi) şu adımlardan geçer. Hepsini `roversafe/pipeline.py` içindeki `process_frame()` sırayla çağırır.

```
Görüntü → ön işleme → arazi analizi → (nesne / gölge / gökyüzü maskeleri) → aday bölgeler → puanlama → öneri
```

| Adım | Dosya ve fonksiyon | Ne yapar | Not |
| --- | --- | --- | --- |
| 1 | `roversafe/preprocessing.py` → `preprocess_image()` | Gri seviyeye çevirir, Gauss/median filtreyle gürültüyü azaltır, isteğe bağlı CLAHE ile kontrastı artırır | Gürültü bastırılmazsa kum dokusu da kenar olarak algılanır |
| 2 | `roversafe/terrain_analysis.py` → `analyze_terrain()` | Canny/Sobel kenarları, 25×25 pencerede kenar yoğunluğu ve yerel varyans (doku) haritası üretir | Kaya ve krater kenarında kenar yoğunluğu ve varyans yüksek, düz kumda düşüktür |
| 3a | `roversafe/obstacle_detection.py` → `YOLOObstacleDetector.detect()` | YOLO11n ile insan, araç gibi nesneleri bulur, etrafına pay ekleyip maske yapar | Araç ve insan gibi nesnelerin üzeri aday olamaz |
| 3b | `roversafe/sky_guard.py` → `detect_shadow()`, `detect_sky()` | Çok karanlık gölgeleri (aydınlık zeminin %50'sinden koyu) ve eğik karede üst kenara bağlı gökyüzünü dışlar | Gölge altındaki zemin görünmez ve yanlışlıkla düz sayılabilir |
| 3c | `roversafe/surface_classification.py`, `roversafe/dense_surface.py` | İsteğe bağlı öğrenilmiş zemin modeli (aşağıda Bölüm 3) | Kenar ve doku analizi zemin türünü ayırt edemez |
| 4 | `roversafe/segmentation.py` → `extract_candidates()`, `find_valid_centers()` | Eşik + morfolojik açma ile temiz alan maskesi; bağlı bileşenler; rover + pay kutusunun **tamamen** sığdığı merkezleri integral görüntüyle bulur | İntegral görüntü, her konumdaki uygun piksel sayısını sabit zamanda verir |
| 5 | `roversafe/landing_score.py` → `score_landing()` | Her geçerli merkeze puan: kenar (0,3) + doku (0,3) + engele uzaklık (0,3) + alan büyüklüğü (0,1) | Ağırlıklar sabittir, sahneye göre normalleştirme yapılmaz; en düşük kabul puanı 0,5 |
| 6 | `roversafe/risk_overlay.py` → `top_candidates()`, `render_risk()` | Birbiriyle çakışmayan en iyi 3 aday ve renkli eleme katmanı | Kırmızı pürüzlü, mor gölge, turuncu nesne, sarı dar alan |
| — | `roversafe/ground_scale.py` → `GroundScale` | Metre/piksel biliniyorsa rover 0,99 × 0,67 m, 0,20 m güvenlik payı ve bırakma hatası payını piksele çevirir | Ingenuity için 3,6 mrad/piksel × 10 m ≈ 3,6 cm/piksel |

## 2. Video

| Dosya | Ne yapar |
| --- | --- |
| `roversafe/temporal_consensus.py` | Ardışık kareleri ORB öznitelikleri + RANSAC homografisiyle hizalar. Öneri 3 analizde aynı yerde görülürse **onaylı** olur; 2 analizden fazla desteksiz kalırsa düşer. Mantıksız hizalamalar (ölçek, kayma, perspektif sınırları) reddedilir. |
| `roversafe/live_analysis.py` | Video oynarken saniyede N kez analiz yapar, aradaki karelerde kutuyu kamera hareketine göre taşır, video sonunda en iyi 5 onaylı örneği seçer (`highlights`). |
| `roversafe/video.py` | Komut satırında videoyu kare kare işleyip `annotated.avi`, `frames.jsonl` ve özet yazar. |

## 3. Derin öğrenme modeli (zemin bölümleme)

| Dosya | Ne yapar |
| --- | --- |
| `roversafe/context_features.py` → `ContextEncoder` | ImageNet'te eğitilmiş ResNet-18'i **dondurur** (ağırlıkları değişmez). `layer2` (128 kanal) ve `layer3` (256 kanal) çıktılarını alır, 35 yerel renk/doku özelliğiyle birleştirir: piksel başına **419 özellik**. |
| `roversafe/dense_surface.py` → `make_head()` | Eğitilen kısım: 1×1 evrişim (419→64) → ReLU → 3×3 evrişim (64→32) → ReLU → 1×1 evrişim (32→2). Yaklaşık 45 bin parametre. Çıktı: "hedef zemin" ve "risk" olasılığı. |
| `scripts/train_dense_mixed.py` | Kentsel (Potsdam) ve doğal (AGT-CV) geliştirme verisiyle eğitim. AdamW (lr 0,001), sınıf ağırlıklı çapraz entropi, yatay/dikey çevirme. Her epoch sonunda doğrulamada eşik seçilir; en iyi epoch kaydedilir. 30 epoch eğitildi; en iyi sonuç 21. epoch'ta geldi, sonrasında aşırı öğrenme başladı. |
| `scripts/freeze_aerial_selection.py` | Seçilen modeli ve eşiği **testten önce** dondurur. |
| `scripts/evaluate_aerial_external.py` | Ayrı tutulmuş doğal arazi test sekansında (AGT-CV Riverbank) precision/recall/IoU ölçer. |

Kabul koşulu: doğrulamada iki alanın her birinde ve testte precision ≥ 0,80 ve recall ≥ 0,40.

## 4. Metre tabanlı mod (yükseklik verisiyle)

| Dosya | Ne yapar |
| --- | --- |
| `roversafe/elevation_analysis.py` | DEM'den eğim, düzlemden sapma (pürüzlülük) ve 3×3 basamak yüksekliği hesaplar. |
| `roversafe/rover_profile.py` | Rover ölçüleri ve sınırları (Husky A200: 0,67 × 0,99 m; 10° eğim, 0,02 m pürüzlülük, 0,05 m basamak). |
| `roversafe/start_site_selection.py` | Ayak izinin tamamen güvenli hücrelere oturduğu başlangıç noktasını seçer ve A* ile çıkışa rota arar. |
| `roversafe/route_cost.py` | Rota için arazi maliyeti (eğim, pürüzlülük, engele yakınlık). |
| `roversafe/start_area_cli.py`, `roversafe/geospatial_io.py`, `roversafe/start_area_export.py` | Manifest okuma, GeoTIFF/GeoJSON yazma ve dosya özetleri. |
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

`scripts/` altındaki diğer dosyalar veri indirme (AeroScapes, Kaggle, AGT-CV, Potsdam, RUGD), eski model denemeleri (`train_surface.py`, `train_potsdam_surface.py`, `train_context_surface.py`), karşılaştırma ve kaynak paketi üretimi içindir. Ana akışın parçası değildir; deneylerin yeniden üretilebilmesi için tutulur. `tests/` altındaki testler her modülün beklenen davranışını kontrol eder.

## 7. Tasarım notları

- Mars için etiketli zemin verisi olmadığından ana karar, etiket gerektirmeyen kenar ve doku analizine dayanır. Derin öğrenme modeli Dünya verisiyle eğitilmiştir ve isteğe bağlı bir filtredir.
- Puan yalnız rover ve payların tamamen sığdığı merkezlerde hesaplanır. Bu merkezler zaten temiz alanda olduğu için puanlar genellikle yüksektir; asıl eleme aday maskesinde yapılır.
- Videoda öneri 3 analizde desteklenmeden onaylanmaz, tek karelik sapmalar onaylı öneriyi değiştirmez.
- Tek görüntüden eğim ölçülemez. Metre tabanlı mod bu nedenle yükseklik verisi kullanır.
