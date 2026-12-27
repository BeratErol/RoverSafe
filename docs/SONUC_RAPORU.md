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

Kentsel (Potsdam) ortofoto üzerinde rover başlangıç/rota görevleri, projenin Mars odaklı kapsamı dışında kaldığı için Aralık 2026'da kaldırıldı. Potsdam karoları yalnız hava modelinin eğitim ve doğrulama verisi olarak kullanılmaya devam eder.

## Video ve performans

Gerçek AeroScapes demo sekansından üretilmiş 20 kareli video kullanıldı. Kaynak görüntüler 1280×720'den 640×360'a indirildi ve MJPG olarak yeniden kodlandı. Kaynağın 10 FPS zamanlaması yapaydır; gerçek uçuş zaman aralığı ölçülmedi. Her profil/adım üç kez çalıştırıldı. Aşağıdaki değerler tekrarların medyanıdır; hız ölçümünde doğruluk değerlendirilmedi.

| Profil | Kare adımı | İşleme FPS | Model kurulumu ve video I/O dahil FPS |
| --- | ---: | ---: | ---: |
| Temel görüntü işleme | 1 | 37,90 | 32,21 |
| Temel görüntü işleme | 3 | 30,97 | 22,69 |
| Birleşik hava modeli | 1 | 1,69 | 1,64 |
| Birleşik hava modeli | 3 | 2,17 | 2,01 |

Ortam: Windows, Python 3.12.14, CPU, OpenCV 4.14.0.94 ve Torch 2.14.1. Donanım kimliği, iş parçacığı sayısı, ilk kare/medyan/P95 süreleri ve model özetleri `outputs/video_delivery/summary.json` içindedir. Model yüklemesi her tekrarda yeniden yapılır. Kare adımları farklı sayıda ve içerikte kare ölçtüğünden fark yalnız adım parametresine bağlanamaz; kare atlamak tek kare çıkarımını hızlandırmaz. Hava modeli mevcut ölçümde gerçek zamanlı değildir. YOLO bu video hız deneyine dahil değildir. Kareler arası görüntü düzlemi hizalaması ve kararlı öneri vardır; dünya koordinatında takip/SLAM ve hareketli kameradan rota güncelleme yoktur.

Tekrar üretim:

```powershell
.\.venv\Scripts\python.exe scripts/create_dataset_video.py
.\.venv\Scripts\python.exe scripts/benchmark_video.py --input data/videos/aeroscapes_demo.avi --surface-config configs/surface_dense_aerial.json --output-dir outputs/video_repeat
```

Veri/model dosyaları önceden hazırlanmalıdır. Temel hattı ölçmek için `--surface-config` kaldırılır. Yeni veya boş çıktı klasörü gerekir. Bütün çıktı videoları yeniden okunur; kare indeksleri adım koşuluyla karşılaştırılır.

### Doğal arazi videosunda kararlı öneri

AGT-CV dış test kaydından (eğitim ve doğrulamada kullanılmadı) ardışık 41 tepeden kare 960×540 videoya dönüştürüldü. Kareler arası hizalama 41 karenin 40'ında başarılı oldu (ilk kare referanstır).

| Yöntem | Öneri verilen kare | Onaylı kararlı öneri | Kamera hareketi çıkarılmış öneri kayması (medyan) | İşleme FPS |
| --- | ---: | ---: | --- | ---: |
| Klasik görüntü işleme | 41/41 | %80,5 | 9,18 px → 3,17 px | 8,91 |
| Eğitilmiş hava modeli (eşik 0,9) | 3/41 | %0 | — | 0,26 |

Klasik yöntem hızlı ve kararlı, ancak ilk 10 karede durgun nehir suyunu düz zemin olarak onayladı; sonrasında otluk alanları önerdi. Eğitilmiş model su, çatı veya otluk alan önermedi; yalnız üç karede asfalt alan seçti ve diğer karelerde öneriden kaçındı. Model eşiği doğrulamada seçildiği için bu test videosuna göre değiştirilmedi. Sonuç, klasik akışın yalnız görsel ön eleme olduğunu ve modelin bu sahnede temkinli davrandığını gösterir; fiziksel emniyet ölçümü değildir.

## Mars ve gezegen yüzeyi analog verileri

Proje bağlamı ERC ve URC'dir: drone, roverın bırakılacağı ve göreve başlayacağı yüzeyi engebeli, kayalık ve kraterli arazide seçer. Bu bağlama en yakın iki açık veri kaynağı kullanıldı.

**Ingenuity Mars helikopteri, 6. uçuş (sol 91).** NASA Mars 2020 ham görüntü yayınındaki (kamu malı) aşağı bakan 640×480 gri navigasyon kamerası kareleri. 106 kare videoya dönüştürüldü (`scripts/download_ingenuity_navcam.py`); sunum için son 6 iniş karesi sabit kuralla çıkarıldı (`scripts/prepare_mars_demo.py`). Kameranın açısal çözünürlüğü 3,6 mrad/piksel, uçuş irtifası 10 m olduğundan görüntü merkezinde yaklaşık 0,036 m/piksel ölçek kullanılır. Klasik akış ve kararlı öneri: 106 karenin 101'inde kare hizalaması başarılı; karelerin %67'sinde onaylı öneri; kamera hareketi çıkarılmış öneri kayması 5,0 px → 2,05 px; 3 onaylı öneri değişimi. Öneriler çoğunlukla taşsız düz kuma düştü. Son karede (iniş sonrası, kamera yere çok yakın) helikopterin kendi gölgesi karenin çoğunu kapladı ve öneri gölgenin içine düştü. Aydınlık zemine göre çok karanlık alanları aday dışı bırakan gölge koruması eklendi (`sky_guard.detect_shadow`); bu karede artık öneri verilmiyor. Gerçek Mars görüntüsünde zemin etiketi olmadığından bu bir doğruluk ölçümü değil, davranış gösterimidir.

**Cinder Lake krater alanı (Arizona).** Apollo döneminden beri gezegen yüzeyi eğitim sahası olarak kullanılan yapay krater alanının USGS İHA türevli DEM'i (doi:10.5066/P13W5FTZ, CC0, yaklaşık 2,1 cm). 4,2 GB'lık dosyanın krater alanını kapsayan 180×180 m'lik bölümü tam çözünürlükte alındı; `scripts/prepare_cinder_lake_mission.py` 40 m'lik pencereyi 5 cm ızgaraya indirger, batıda başlangıç bölgesi ve doğuda çıkışı planlamadan önce sabit oranlarla tanımlar. Veri setinde ortofoto olmadığından karar yalnız yükseklik geometrisine dayanır; görüntü katmanı gölgelendirmedir.

| Pencere merkezi (UTM 12N) | Durum | Eğim | Pürüzlülük | Rota |
| --- | --- | ---: | ---: | ---: |
| 454090, 3907090 | Çıkış krater kenarı eğiminde; `exit_goal_not_traversable` | — | — | — |
| 454100, 3907030 | `candidate_selected`, 75 339 uygun başlangıç merkezi | 4,65° | 0,0048 m | 25,75 m |

**Görüntüden yapılan önerinin yükseklik verisiyle doğrulanması.** `scripts/evaluate_cinder_lake.py`, 180 m'lik kesiti 5 × 5 pencereye (her biri 38,4 m, 0,075 m/piksel) böler. Her pencereden yalnız Mars tonlu görüntü üretilir; işlem hattı yükseklik değerlerini görmeden Husky ayak izi + 0,20 m güvenlik payı + 1 m bırakma payıyla en iyi 3 noktayı önerir. Doğruluk etiketi DEM'den çıkarılır: hücre eğim ≤ 10°, pürüzlülük ≤ 0,02 m ve basamak ≤ 0,05 m ise güvenlidir. Öneri, ayak izi + 0,20 m pay tamamen güvenli hücrelerdeyse doğru sayılır.

| Ölçüt | Sonuç |
| --- | ---: |
| Öneri verilen pencere | 25 / 25 |
| En iyi öneri güvenli | 25 / 25 (%100) |
| İlk 3 aday güvenli | 74 / 75 (%98,7) |
| En iyi önerinin bırakma alanında güvenli hücre oranı (ortalama) | %100 |
| Aynı pencerelerde rastgele seçilen noktanın güvenli olma oranı | %70,5 |

En zor beş pencerede (rastgele seçimin güvenli olma oranı %38–56) de en iyi öneri güvenliydi. Bırakma payı 0 m ve 2 m alındığında en iyi öneri yine 25/25 güvenli kaldı. Sınırlama: görüntü aynı DEM'den üretildiği için kaya ve kenarlar gerçek fotoğraftan daha belirgindir; sonuç gerçek kamera görüntüsü için üst sınıra yakındır. Görüntü hafif eğimleri tek başına göremez; krater iç yamaçları DEM'de güvensiz çıktığı halde görüntüde zayıf görünür, öneriler bu bölgelerden uzak düşmüştür.

Husky A200 referans ölçüleri ve proje varsayımı sınırlar (10° eğim, 0,02 m pürüzlülük) değiştirilmedi. Pürüzlülük medyanı yaklaşık 0,003 m'dir; hücrelerin %98,7'si sınırın altındadır. Bu analog saha Mars değildir ve DEM'in fotogrametri hatası ayrıca kalibre edilmedi.

## Kurulum ve teslim kontrolü

Kaynak paketi veri, model ve sanal ortam içermez. Dosya SHA-256 listesi `RELEASE_MANIFEST.json` içindedir. Yeni bir Python 3.12 sanal ortamı ve kaynak paketinin ayrı açılmış kopyasıyla prova yapılır:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-geospatial-lock.txt -r requirements-surface-lock.txt -r requirements-data.txt
.\.venv\Scripts\python.exe scripts/verify_installation.py --output-dir outputs/install_check
```

Kontrol; `pip check`, örnek görüntü, referans roverla 12 senaryolu metrik demo, sentetik video/codec ve otomatik testleri çalıştırır. Ortamın sistem paketlerini kullanmadığı ve açılmış kaynakların SHA-256 eşleşmesi kaydedilir. Bağlam/YOLO bağımlılıkları kurulmadıysa ilgili testler açıkça atlanır; tüm modeller temiz ortamda sınanmış sayılmaz. Geliştirme ortamındaki tam test kaydı ayrıca tutulur. Kilitli paketlerin indirilmesi internet gerektirir; kurulum sonrası sentetik demo veri/model indirmez.

Prova sonucunda paket tutarlılığı, örnek görüntü, 12 senaryolu referans rover demosu ve video/codec kontrolü geçti. Yeni ortamda 148 test geçti; Torch (3) ve bağlam modeli (4) bağımlılıkları kurulmadığından 7 isteğe bağlı test atlandı. Geliştirme ortamında 155 testin tamamı atlanmadan geçti. Açılmış kaynak paketinin dosya özetleri eşleşti; sistem paketleri kullanılmadı. Bu prova tam model ortamının temiz kurulum testi olarak sunulmaz.

Son kanıtlar `outputs/delivery_2026-12/report.html` içinde birleştirilir; kurulum logları, video raporu, mesafe deneyi ve model testleri ayrı kaynak kayıtlarına bağlıdır.

## Açık sınırlar

Husky A200 en/boy ölçüleri üretici referansıdır; eğim, pürüzlülük ve engel sınırları proje varsayımlarıdır. Fiziksel saha testi, sensör hata kalibrasyonu, zemin taşıma kapasitesi/kayma ölçümü ve yarışma organizatörü onayı bulunmaz. Doğal drone verisinde aynı ızgarada DSM olmadığından doğal görüntü testi ve kentsel metre tabanlı test ayrı kanıtlardır. Bunlar mevcut donanım/veri ile kapatılamayan doğrulama sınırlarıdır.
