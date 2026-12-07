# Geliştirme ve tamamlama planı

## Hedef ve tamamlanma ölçütü

RoverSafe, havadan görüntülenen arazide rover için başlangıç alanı önerir veya verilen sabit başlangıcı değerlendirir. RGB akışı görsel ön eleme yapar. Metre tabanlı akış eşleşen RGB, DSM/DTM ve görev maskeleriyle çalışır. Drone taşıma, uçuş kontrolü ve rover sürüş kontrolü kapsamda değildir.

Çalışan prototipin tamamlanma ölçütleri: dosyadan görüntü/video işleme, metre ölçekli rover profili, zorunlu arazi/alan koşulları, çıkışa bağlanan rota, aday yokken öneriden kaçınma, izlenebilir çıktılar, internetsiz örnek, otomatik testler ve tekrar üretilebilir deney araçlarıdır. Fiziksel uygunluk doğrulaması ayrı bir kabul aşamasıdır.

## İş paketleri ve mevcut durum

| Paket | Durum | Kabul kanıtı |
| --- | --- | --- |
| Ön işleme ve arazi özellikleri | Uygulandı | Gauss/medyan, CLAHE, Sobel/Canny, yerel doku; ilgili birim testleri |
| Aday bölge ve görsel puanlama | Uygulandı | Tam rover ayak izi, çevre payı, aday yoksa çekimser karar |
| Nesne ve zemin ayrımı | Uygulandı; saha doğruluğu sınırlı | YOLO, renk/doku modelleri ve yoğun hava modelleri; model/eşik kaydı |
| Görüntü ve kayıtlı video | Uygulandı | Ortak kare akışı, JSONL kayıtları ve video testleri |
| Metre tabanlı değerlendirme | Uygulandı | Eğim, düzlem kalıntısı, yerel yükseklik aralığı; CRS/ızgara/çözünürlük denetimi |
| Görev ve rota | Uygulandı | İzinli alan, tam başlangıç ayak izi, sabit nokta korunması, dört komşulu A* |
| Arazi maliyetli rota | Uygulandı | Rover ayak izinde en kötü arazi şiddeti, engel yakınlığı, ağırlıklı A*, bağımsız Dijkstra testi |
| Yükseklik belirsizliği | Uygulandı | Nominal ve sağlanan mutlak hata sınırı; bilinmeyen kaliteyi dışlama |
| Coğrafi çıktı ve izlenebilirlik | Uygulandı | WGS84 GeoJSON, kaynak CRS'de GeoTIFF, girdi SHA-256 ve rota açıklığı |
| İnternetsiz görev demosu | Uygulandı | Sentetik GeoTIFF/manifest üreticisi; gerçek veri veya model gerekmez |
| Tek komut demo ve kaynak paketi | Uygulandı | İki rota yöntemi, 12 kabul senaryosu, SHA-256 dosya listeli ZIP |
| Otomatik kabul senaryoları | Uygulandı | 12 görev; beklenen durum, rota uçları, komşuluk ve açıklık kontrolü |
| CI ve tekrar üretim | Yapılandırıldı | Birim testleri ve kabul komutu; GitHub çalıştırması ayrıca kontrol edilir |
| Veri hazırlama/eğitim/deney | Uygulandı | AeroScapes, Kaggle ve Potsdam araçları; sahne/karo ayrımı; sabit test eşiği |
| Toplu görev karşılaştırması | Uygulandı | Görev eşleşmesi, sonradan referans okuma, bilinmeyen etiket ve rota zarfı ölçümü, HTML/JSON/CSV raporu |
| Araziye özel algılama başarısı | Veri kapsamındaki kabul koşulları geçti | Ayrı AGT-CV drone sekansı; precision %87,86, recall %53,65; fiziksel emniyet etiketi değildir |
| Gerçek rover ve yükseklik doğruluğu | Açık | Ölçülmüş araç sınırları ve sensör doğruluğu gerekir |

## Uygulama sırası

1. **Çekirdek karar hattı:** Zorunlu koşulları puandan önce uygula; fiziksel ölçeği olmayan RGB ile metre kararı verme. Tamamlandı.
2. **Tekrar üretilebilir örnek:** Ağsız veri üretimi ve bir komutla çalıştırılabilir görev örneği sağla. Tamamlandı.
3. **Hata senaryoları:** Düz zemin, dolaşılabilir engel, kapalı duvar, dar geçit, küçük başlangıç bölgesi, dik zemin, eksik yükseklik, hata sınırı, yasak çıkış, eksik çıkış, kabul/reddedilen sabit başlangıç. Tamamlandı.
4. **Çıktı ve denetim:** JSON, PNG, NPZ, GeoJSON ve GeoTIFF; kullanılan girdilerin özetleri; başarısız tekrar çalıştırmada eski sonucu geçersizleştirme. Tamamlandı.
5. **Gerçek veri kontrolü:** İlk modellerin ret sonuçları korunur. Yoğun kentsel model + YOLO, ayrı geniş bölge görevinde aday seçti; 5 metre başlangıç–çıkış ayrımıyla 6,05 metre rota üretti. Birleşik modelin doğal arazi test koşulları geçti; kentsel görevlerdeki retleri ayrıca kayıtlıdır. Sabit görevler ve model kapsamları birleştirilerek başarı gösterilmez.
6. **Bağımsız saha kabulü:** Yeni sahada görev maskeleri ve çıkış, planlayıcının sonucundan bağımsız tanımlanır. Rover ölçüleri, zemin etiketleri ve yükseklik doğruluğu doğrulanır. Bu girdiler olmadan tamamlandı sayılmaz.

## Deney protokolü

- Geliştirme, doğrulama ve test sahneleri ayrılır. Aynı uçuşun komşu kareleri veya aynı karonun kırpmaları bağımsız saha sayılmaz.
- Filtre, kenar yöntemi, zemin modeli ve nesne filtresi karşılaştırılır. Seçim doğrulamada yapılır; test eşiği sonradan değiştirilmez.
- Görsel sınıf precision/recall/IoU değerleri, fiziksel geçilebilirlikten ayrı raporlanır.
- Öneri oranı, uygun aday yokken çekimserlik, ayak izi/rota semantik uyuşmazlığı ve çalışma süresi birlikte değerlendirilir.
- Yükseklik hata sınırı duyarlılığı ayrı çalıştırılır. Varsayılan sınır gerçek sensör kalibrasyonu gibi gösterilmez.
- Başarısız ve hazırlanamayan örnekler sonuç tablosunda kalır. Önerisiz sonuçlara otomatik başarı puanı verilmez.
- Her deneyde manifest, model özeti, eşik, çözünürlük ve kullanılan araç profili saklanır.

## Veri stratejisi

Mevcut AeroScapes ve Kaggle görüntüleri RGB deneyleri için; Potsdam eşleşen ortofoto/yükseklik analizi için kullanılır. Bunlar yarışma arazisinin birebir karşılığı değildir. Daha fazla benzer görüntü indirmek tek başına bu farkı kapatmaz.

Yeni saha girdisi için gerekenler: aynı ızgarada ortofoto ve metre cinsinden DSM/DTM, izinli hareket maskesi, başlangıç bölgesi, bağımsız çıkış hedefi, gözden geçirilmiş zemin/risk etiketleri ve ölçülmüş rover profili. Tek YouTube videosu yükseklik/ölçek ve araç hareket sınırlarını doğrulamaz. Video tabanlı görsel demo, metre tabanlı kabulden ayrı tutulur.

## Haftalık pazartesi kontrolü

İşler hafta gelene kadar bekletilmez. Aşağıdaki sıra inceleme ve gerçek değişiklikleri kaydetme içindir; otomatik commit veya geriye dönük kayıt üretmez.

| Kontrol | İnceleme konusu | Mevcut çıktı |
| --- | --- | --- |
| 1 | Çekirdek ve sentetik kabul | Tamamlandı: otomatik testler, 12 senaryo ve coğrafi çıktılar |
| 2 | Gerçek veri hata analizi | Tamamlandı: ret kayıtları, ayak izi tanıları ve referans karşılaştırması |
| 3 | Model ve parametre karşılaştırması | Tamamlandı: sabit test ayrımları ve dondurulmuş model/eşik kayıtları |
| 4 | Rover ve yükseklik profili | Referans kapsamı tamamlandı; fiziksel hareket limitleri/sensör kalibrasyonu yok |
| 5 | Video ve çalışma süresi | Tamamlandı: aynı gerçek video, iki profil, iki kare adımı, üç tekrar ve yeniden okuma |
| 6 | Bağımsız saha değerlendirmesi | Ayrı doğal drone sekansı ölçüldü; coğrafi bağımsızlık ve fiziksel kabul doğrulanmadı |
| 7 | Tekrar kurulum ve teslim kontrolü | Tamamlandı: ayrı ortam ve açılmış kaynak paketi, kullanım/sonuç raporu ve sunum metni |

Commit mesajları İngilizcedir. Yalnızca gerçek değişiklik varsa commit hazırlanır. Kullanıcının commit mesajını onaylama tercihi korunur.

Yazılım teslim provasının kanıtları `outputs/delivery/report.html` içinde toplanır. Temiz ortamda 139 test geçti, isteğe bağlı Torch bağımlılığı olmayan 6 test açıkça atlandı; geliştirme ortamında 145 testin tamamı geçti. Kaynak paketinin ayrı kopyasında dosya özetleri eşleşti; sistem paketleri kullanılmadı. GitHub CI yapılandırması yerel prova yerine uzakta çalıştırılmış sayılmaz. Fiziksel kabul, mevcut veri ve donanımla tamamlanmış olarak işaretlenmez.

## Açık kısıtlar

Yerel doğrulamada 145 otomatik test ve 12 sentetik görev kontrolü geçti. Sentetik görev sayısı, bu kontrolleri de içeren test sayısından ayrı bir yazılım kabul özetidir; bağımsız saha sayısı değildir. Husky A200 yayımlanmış boyutlarıyla iki rota yöntemi ve aynı 12 senaryo ayrıca çalıştırıldı.

Asgari başlangıç–çıkış mesafesi ve ayak izi ret tanıları eklendi. Dört sentetik ve 16 gerçek veri analiziyle mesafe koşulları ve GeoTIFF/NPZ çıktı tutarlılığı kontrol edildi. Aynı kentsel görevde model + YOLO, 5 metre ayrım koşuluna 6,05 metrelik rota verdi; 20 metre koşulunda öneri üretmedi. Model/eşik veya fiziksel sınırlar gevşetilmedi. Bu tekrarlar bağımsız yeni saha sayılmaz; ayrıntılar [hava doğrulama belgesindedir](HAVA_DOGRULAMA.md).

Toplu akış ayrıca dört sabit Potsdam görevi üzerinde iki yöntemle ve önceden incelenmiş dört referans destekli demo üzerinde üç yöntemle çalıştırıldı. Toplam 20 analiz kaydı üretildi. Sabit görevlerde iki yöntem de çıkışları reddetti. Referans destekli demoların dördünde referans aday seçerken AeroScapes modeli birinde, Potsdam modeli hiçbirinde öneri verdi. Bu sonuçlar algılama/alan aktarımı sınırlamasını gösterir; test eşiklerini sonuca göre değiştirmek için kullanılmaz. Bu görüntüler bağımsız yarışma sahaları değildir.

Referans rover boyutları üretici kaynağıyla eşleştirildi; hareket sınırları varsayım olarak kaldı. ERC ve URC sürümlerindeki görev kapsamı kodda ayrıldı; bu, bütün yarışma kurallarının denetimi değildir. Doğal arazi yer kamerası bağlam modeli, yoğun kentsel hava modeli ve birleşik hava modeli kendi doğrulama/test koşullarını geçti. Hava testinde AGT-CV Riverbank sekansı eğitim ve doğrulamadan ayrı tutuldu. Ayrıntılı veri ayrımları, sonuçlar ve tekrar üretim [model doğrulama belgesindedir](MODEL_DOGRULAMA.md).

Zemin sınıfı fiziksel emniyet etiketi değildir. Dairesel rota açıklığı araç yöneliminden bağımsız, muhafazakâr bir yaklaşımdır; dinamik sürüş, zemin taşıma kapasitesi ve kayma modellenmez. Kamera hareketi için dünya koordinatında takip/SLAM bulunmaz. Ayrı doğal arazi drone test sekansında kabul eşiği geçildi; bu coğrafi saha bağımsızlığı veya fiziksel saha doğrulaması değildir. Yarışmaya hazır olduğu iddia edilmez.
