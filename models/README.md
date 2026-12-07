# Modeller

## Nesne tespiti

`yolo11n.pt`, Ultralytics'in önceden eğitilmiş nesne tespit modelidir. `scripts/download_yolo_model.py` ile hazırlanır. Bağımlılıkları `requirements-yolo.txt` içindedir.

## Yüzey sınıflandırma

| Dosya | Açıklama | Eğitim aracı |
| --- | --- | --- |
| `surface.joblib` | AeroScapes görüntülerinden eğitilen ExtraTrees modeli | `scripts/train_surface.py` |
| `surface_potsdam.joblib` | Potsdam görüntülerinden eğitilen alternatif yüzey modeli | `scripts/train_potsdam_surface.py` |

Eski yüzey modelleri renk ve yerel dokudan çıkarılan 14 özellik kullanır. `color_texture_multiscale_v2`, farklı pencere büyüklüklerinden 35 özellik çıkarır. İsteğe bağlı `resnet18_context_v3`, bunları dondurulmuş ResNet18 katmanlarıyla birleştirerek 419 özellik üretir. Piksel koordinatları veya referans etiketler tahmin girdisi değildir.

Bağlam modeli için `requirements-context.txt` ve `scripts/download_context_encoder.py` gerekir. Ağırlıklar otomatik indirilmez; model kaydındaki kodlayıcı SHA-256 değeri yüklemede doğrulanır. `scripts/train_context_surface.py` eğitim, doğrulama ve test sırasını korur. `scripts/export_context_config.py`, model ve kodlayıcı özetlerini ve iki kalite eşiğini kontrol ederek yapılandırma dışa aktarır.

`configs/surface_context_ground.json`, yer kamerası için doğrulanmış yerel çalışma kaydına işaret eder. Model dosyası `outputs/context_ground/` altında ayrıca üretilmelidir; kaynak paketi bu dosyayı içermez. Bu profil hava görüntüsü değerlendirmesinde kullanılamaz.

`resnet18_dense_v4`, aynı 419 özellik üzerinde öğrenilmiş evrişimli bölümleme başlığıdır. `.pth` dosyası yalnız `weights_only=True` ile yüklenir; bağımsız ResNet kodlayıcı özeti yine kontrol edilir. Eğitimde altı sınıflı kentsel başlık veya iki sınıflı birleşik zemin başlığı kullanılabilir. Büyük görüntüler eğitim ölçeğini koruyan, 4 piksel ızgarasına hizalı örtüşen pencerelerle işlenir.

`configs/surface_dense_urban.json`, yalnız kentsel Potsdam doğrulama/test koşulunu geçen modeli seçer; doğal arazi başarısı bu profilden çıkarılmaz. Hava modelinin ayrı alanlardaki deneyleri ve tekrar üretim [hava doğrulama belgesindedir](../docs/HAVA_DOGRULAMA.md).

Modelin yanındaki JSON dosyası eğitim örneklerini, parametreleri, sınıf sayılarını ve dosya özetlerini kaydeder. Model seçimi ve eşik, kullanılan ayar dosyasında belirtilir. Sınıf puanı fiziksel güvenlik olasılığı değildir.

İkili model ağırlıkları depoya eklenmez. Yalnızca güvenilir yerel `joblib` dosyalarını yükleyin. Sabit bağımlılık sürümleri için ilgili `requirements-*-lock.txt` dosyalarını kullanın.
