# RoverSafe sonuç raporu

## Amaç ve kapsam

RoverSafe, drone görüntülerinde rover için başlangıç alanı önerir veya verilen başlangıç noktasını değerlendirir. Eşleşen yükseklik verisi sağlandığında rover boyutları, arazi koşulları ve çıkışa erişim birlikte kontrol edilir. Drone uçuş kontrolü, roverın drone ile taşınması ve rover sürüş kontrolü bu uygulamanın parçası değildir.

RGB çıktısı görsel ön elemedir. Tek görüntüden gerçek eğim, ölçek, zemin taşıma kapasitesi veya fiziksel emniyet çıkarılmaz. Metre tabanlı değerlendirmede ortofoto, yükseklik rasterı ve görev maskeleri aynı ızgarada olmalıdır.

## Yöntem

1. Görüntü okunur; gri seviye, gürültü azaltma ve isteğe bağlı CLAHE uygulanır.
2. Kenar yoğunluğu ve yerel doku hesaplanır. Öğrenilmiş zemin ayrımı ve isteğe bağlı YOLO engel tespitiyle aday alanlar sınırlandırılır.
3. Metre tabanlı akışta eğim, düzlem kalıntısı, yerel yükseklik aralığı, veri geçerliliği ve sağlanan yükseklik hata sınırı denetlenir.
4. Roverın ayak izi ve çevre payı tüm aday alanda kontrol edilir. Hareket için yönelimden bağımsız, muhafazakâr dairesel zarf kullanılır.
5. Başlangıç bölgesi, sabit nokta, izinli hareket alanı, çıkış erişimi ve varsa asgari başlangıç–çıkış mesafesi uygulanır. Zorunlu koşullar puanlamadan önce gelir.
6. Aday seçilir; en kısa veya arazi maliyetli A* rotası üretilir. Uygun aday yoksa öneri verilmez.
7. JSON, PNG, NPZ, GeoJSON ve GeoTIFF çıktıları; girdi/model özetleri ve ret gerekçeleri kaydedilir.

## Veriler ve ölçümler

Potsdam geliştirme/doğrulama/test karoları ayrıdır. Doğal arazi için AGT-CV geliştirme, doğrulama ve test kayıt sekansları ayrılmıştır. Son eşik testten önce dondurulmuştur. Sekans ayrımı, doğrulanmış coğrafi saha bağımsızlığı anlamına gelmez.

| Deney | Precision | Recall | IoU |
| --- | ---: | ---: | ---: |
| Önceki model, Potsdam test karosu | %72,49 | %56,22 | %46,33 |
| Yoğun kentsel model, aynı test karosu | %89,76 | %54,58 | %51,38 |
| Birleşik model, ayrı doğal arazi drone sekansı | %87,86 | %53,65 | %49,94 |

Mimari ve geliştirme verisi birlikte değiştiğinden ilk iki satır yalnız mimari etkisini ölçmez. Kabul koşulu precision ≥ 0,80 ve recall ≥ 0,40'tır; birleşik modelde iki doğrulama alanı da ayrı ayrı geçmelidir. Bu eşikler proje semantik kalite koşullarıdır. Ayrıntılar [hava doğrulama belgesindedir](HAVA_DOGRULAMA.md).

Gerçek RGB + DSM zincirinde kentsel model ve YOLO, Husky A200 referans boyutlarıyla çalıştırıldı. Aynı çıkış ve arazi üzerinde 5 metre kuş uçuşu ayrım koşulunda 5,03 metre ayrım ve 6,05 metre rota bulundu. 20 metre koşulunda öneri verilmedi. Kabul edilen rotalarda etiketli hedef dışı alan kesişimi sıfırdı; bu sonuç fiziksel sürüş testi değildir. Birleşik modelin kentsel çıkışları reddettiği örnekler korunur.

## Video ve performans

Gerçek AeroScapes demo sekansından üretilmiş 20 kareli video kullanıldı. Kaynak görüntüler 1280×720'den 640×360'a indirildi ve MJPG olarak yeniden kodlandı. Kaynağın 10 FPS zamanlaması yapaydır; gerçek uçuş zaman aralığı ölçülmedi. Her profil/adım üç kez çalıştırıldı. Aşağıdaki değerler tekrarların medyanıdır; hız ölçümünde doğruluk değerlendirilmedi.

| Profil | Kare adımı | İşleme FPS | Model kurulumu ve video I/O dahil FPS |
| --- | ---: | ---: | ---: |
| Temel görüntü işleme | 1 | 37,90 | 32,21 |
| Temel görüntü işleme | 3 | 30,97 | 22,69 |
| Birleşik hava modeli | 1 | 1,69 | 1,64 |
| Birleşik hava modeli | 3 | 2,17 | 2,01 |

Ortam: Windows, Python 3.12.14, CPU, OpenCV 4.14.0.94 ve Torch 2.14.1. Donanım kimliği, iş parçacığı sayısı, ilk kare/medyan/P95 süreleri ve model özetleri `outputs/video_delivery/summary.json` içindedir. Model yüklemesi her tekrarda yeniden yapılır. Kare adımları farklı sayıda ve içerikte kare ölçtüğünden fark yalnız adım parametresine bağlanamaz; kare atlamak tek kare çıkarımını hızlandırmaz. Hava modeli mevcut ölçümde gerçek zamanlı değildir. YOLO bu video hız deneyine dahil değildir. Takip/SLAM ve hareketli kameradan dünya koordinatında rota güncelleme yoktur.

Tekrar üretim:

```powershell
.\.venv\Scripts\python.exe scripts/create_dataset_video.py
.\.venv\Scripts\python.exe scripts/benchmark_video.py --input data/videos/aeroscapes_demo.avi --surface-config configs/surface_dense_aerial.json --output-dir outputs/video_repeat
```

Veri/model dosyaları önceden hazırlanmalıdır. Temel hattı ölçmek için `--surface-config` kaldırılır. Yeni veya boş çıktı klasörü gerekir. Bütün çıktı videoları yeniden okunur; kare indeksleri adım koşuluyla karşılaştırılır.

## Kurulum ve teslim kontrolü

Kaynak paketi veri, model ve sanal ortam içermez. Dosya SHA-256 listesi `RELEASE_MANIFEST.json` içindedir. Yeni bir Python 3.12 sanal ortamı ve kaynak paketinin ayrı açılmış kopyasıyla prova yapılır:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-geospatial-lock.txt -r requirements-surface-lock.txt -r requirements-data.txt
.\.venv\Scripts\python.exe scripts/verify_installation.py --output-dir outputs/install_check
```

Kontrol; `pip check`, örnek görüntü, referans roverla 12 senaryolu metrik demo, sentetik video/codec ve otomatik testleri çalıştırır. Ortamın sistem paketlerini kullanmadığı ve açılmış kaynakların SHA-256 eşleşmesi kaydedilir. Bağlam/YOLO bağımlılıkları kurulmadıysa ilgili testler açıkça atlanır; tüm modeller temiz ortamda sınanmış sayılmaz. Geliştirme ortamındaki tam test kaydı ayrıca tutulur. Kilitli paketlerin indirilmesi internet gerektirir; kurulum sonrası sentetik demo veri/model indirmez.

Prova sonucunda paket tutarlılığı, örnek görüntü, 12 senaryolu referans rover demosu ve video/codec kontrolü geçti. Yeni ortamda 139 test geçti; Torch kurulmadığından 6 isteğe bağlı test atlandı. Geliştirme ortamında 145 testin tamamı geçti. Açılmış kaynak paketinin dosya özetleri eşleşti; sistem paketleri kullanılmadı. Bu prova tam model ortamının temiz kurulum testi olarak sunulmaz.

Son kanıtlar `outputs/delivery/report.html` içinde birleştirilir; kurulum logları, video raporu, mesafe deneyi ve model testleri ayrı kaynak kayıtlarına bağlıdır.

## Açık sınırlar

Husky A200 en/boy ölçüleri üretici referansıdır; eğim, pürüzlülük ve engel sınırları proje varsayımlarıdır. Fiziksel saha testi, sensör hata kalibrasyonu, zemin taşıma kapasitesi/kayma ölçümü ve yarışma organizatörü onayı bulunmaz. Doğal drone verisinde aynı ızgarada DSM olmadığından doğal görüntü testi ve kentsel metre tabanlı test ayrı kanıtlardır. Bunlar mevcut donanım/veri ile kapatılamayan doğrulama sınırlarıdır.
