# Doğal arazi drone verisiyle değerlendirme

## Veri ve ayrım

[AGT-CV](https://www.cs.drexel.edu/imaple/AGT-CV/) resmî üniversite arşivinden sabit sekans/kare seçimiyle hazırlanır. Forest Road geliştirmede 32 görüntü; Forest Trail doğrulamada 16; Riverbank dış testte 16 görüntü sağlar. Her görüntü en uzun kenarı 960 piksel olacak şekilde ölçeklenir.

Kanonik anotasyon listesinde ilk/son 20 kare dışlanır; kalanlardan eşit indeks aralıklarıyla seçim yapılır. Şema için incelenen ilk kare teste girmez. Sekans ve dosya özetleri geliştirme/doğrulama/test arasında çakışamaz. Ayrı kayıt sekansı, doğrulanmış coğrafi saha bağımsızlığı değildir; aynı kaydın kareleri ilişkilidir.

Hedef: trail/gravel/concrete/asphalt. Sky ve anotasyonsuz alanlar bilinmeyendir. Diğer etiketli sınıflar hedef dışıdır; örtüşmede risk etiketi üstün gelir. Desteklenmeyen RLE kodlaması sessizce atlanmaz. Anotasyonlar yazarların SAM3 destekli etiketleridir; fiziksel sürülebilirlik ölçümü değildir.

İndirme aracı tüm rosbag arşivini indirmez; RAR5 Quick Open dizinini ve seçilen üyeleri okur. Dizin, gerçek başlık, CRC32 ve SHA-256 denetlenir; sıkıştırılmış üyelerde RAR5 destekli Windows tar gerekir.

## Eğitim, seçim ve dış test

Birleşik hava başlığı 196 kentsel ve 64 doğal geliştirme penceresiyle eğitilir. Her doğrulama alanında ayrı ayrı precision ≥ 0,80 ve recall ≥ 0,40 gerekir; yüksek kentsel başarı doğal alandaki başarısızlığı ortalamayla gizleyemez.

Son eşik, üretimde kullanılan pencereleme ve tam çözünürlükte iki doğrulama alanıyla dondurulur. Dış test bu seçimden sonra bir kez çalışır; testten sonra yeniden seçim ve mevcut test kaydının üzerine yazma reddedilir. Test JSON'u seçim kaydının SHA-256 değerine bağlıdır.

| Tam çözünürlükte birleşik model | Precision | Recall | IoU |
| --- | ---: | ---: | ---: |
| Kentsel doğrulama | %81,11 | %43,81 | %39,75 |
| Doğal arazi doğrulama | %82,60 | %80,29 | %68,68 |
| Ayrı doğal arazi test sekansı | %87,86 | %53,65 | %49,94 |

Doğrulamada seçilen eşik 0,90'dır. Dış test 16 görüntü içerir. Bilinmeyen alanlar precision/recall hesabına katılmaz; bilinen etiket kapsamı ve bilinmeyen kabul oranı ayrıca kaydedilir. Bu sonuçlar zemin sınıflandırmasını ölçer, fiziksel emniyet yüzdesi değildir.

## Tekrar üretim

Potsdam protokolü, kentsel başlangıç modeli ve kodlayıcı önce model eğitim belgesindeki adımlarla hazırlanır. Model ağırlıkları ve büyük veriler Git deposunda bulunmaz. Python 3.12 ortamında:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-context.txt -r requirements-data.txt
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split development
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split validation
.\.venv\Scripts\python.exe scripts/train_dense_mixed.py --output-dir outputs/dense_aerial_joint --epochs 30
.\.venv\Scripts\python.exe scripts/freeze_aerial_selection.py --study outputs/dense_aerial_joint
.\.venv\Scripts\python.exe scripts/prepare_agt_cv.py --split external_test
.\.venv\Scripts\python.exe scripts/evaluate_aerial_external.py --study outputs/dense_aerial_joint --output-dir outputs/aerial_natural_external
```

Not: Model 30 epoch eğitildi. En iyi doğrulama sonucu 21. epoch'ta (eşik 0,9) geldi ve o epoch kaydedildi; 22–30. epoch'larda eğitim kaybı düşse de doğrulama başarısı artmadı (aşırı öğrenme). Eğitim sabit tohumla (seed 42) çalıştığı için 24 ve 30 epoch'luk çalıştırmalar aynı modeli (aynı SHA256) seçer. 30 epoch kaydı: `outputs/dense_aerial_joint_e30`, dış test: `outputs/aerial_natural_external_e30`. Eğitim CPU'da yaklaşık 29 dakika sürdü.


Her yeni deney için yeni çıktı klasörleri kullanılır. Hazır veri manifesti üzerine yazılmaz. Testin görselleri, görüntü başına ölçümleri ve özetleri dış test klasöründe report.html ve test.json olarak saklanır; eğitim klasöründeki test.json seçim dosyasına bağlanır. configs/surface_dense_aerial.json aynı yerel modelin tek görüntü/video ön elemesinde kullanılması içindir.

## Sınırlar

Bu alt kümede RGB ile aynı ızgarada drone DSM bulunmaz. Doğal arazi RGB testi, kentsel Potsdam metre tabanlı görevinden ayrı kanıttır. Birleşik modelin kentsel görevlerde öneri vermediği kayıtlar vardır; kentsel ve birleşik profiller her arazide eşdeğer değildir. Fiziksel rover testi, zemin taşıma kapasitesi, kayma ve organizatör onayı doğrulanmaz.
