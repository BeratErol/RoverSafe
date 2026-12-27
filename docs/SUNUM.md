# RoverSafe sunum metni

## 1. Problem

ERC ve URC gibi rover yarışmalarında drone, rover'ın ulaşamadığı yerleri görmek ve parkuru keşfetmek için kullanılır (URC 2026 Delivery görevinde drone parkurun her yerini keşfedebilir; ERC'de drone görüntü toplar). RoverSafe bu keşif görüntüsünü bir adım ileri taşır: rover'ın bırakılacağı ve göreve başlayacağı yüzeyi önerir. Bu bir yarışma kuralı değil, yarışmalardan esinlenen görev senaryosudur. Mars benzeri arazi engebeli, kayalık ve kraterlidir; alan yalnız geniş görünmesiyle uygun sayılmaz. Engeller, eğim, rover boyutları ve çıkışa erişim birlikte değerlendirilmelidir. RoverSafe, kuşbakışı drone görüntüsünü ve varsa yükseklik modelini bu başlangıç alanı kararında kullanır.

## 2. Girdi ve çıktı

Girdi: görüntü veya kayıtlı video; metre tabanlı görevde ayrıca eşleşen DSM/DTM, görev maskeleri, rover profili ve çıkış. Çıktı: aday alanlar, seçilen başlangıç, rota veya açık ret gerekçesi; görseller ve coğrafi dosyalar.

## 3. İşlem hattı

Ön işleme → kenar/doku → öğrenilmiş zemin ve nesne analizi → yükseklik/rover koşulları → aday seçimi → rota → görselleştirme. Zorunlu koşulu geçemeyen alan, yüksek puanla kabul edilemez.

## 4. Rovera göre karar

Yayımlanmış Husky A200 boyutları kullanılır. Ayak izi ve çevre payı alanın tamamında denetlenir. Rota için muhafazakâr hareket açıklığı aranır. Boyutlar referanslıdır; hareket sınırları proje varsayımlarıdır.

## 5. Veri ve deney tasarımı

Potsdam eşleşen görüntü ve yükseklik sağlar. AGT-CV doğal arazi drone görüntülerini sağlar. Eğitim, doğrulama ve test ayrılır; eşik doğrulamada seçilir. Aynı kaydın komşu kareleri ayrı saha gibi sunulmaz.

## 6. Sonuçlar

Kentsel testte yoğun model precision %89,76 ve recall %54,58 elde etti. Ayrı doğal drone sekansında birleşik model precision %87,86 ve recall %53,65 elde etti. Bunlar zemin sınıflandırma ölçümleridir; fiziksel emniyet yüzdesi değildir. Kentsel ve birleşik modelin kapsamları farklıdır.

## 7. Görev örneği ve ret davranışı

Aynı gerçek görüntü/DSM görevinde 5 metre ayrım koşuluna 6,05 metre rota bulundu. 20 metre için uygun başlangıç bulunmayınca öneri verilmedi. Nokta merkezinin geçmesi tek başına yeterli değildir; ayak izi ve hareket zarfının ret gerekçeleri gösterilir.

## 8. Video ve yazılım doğrulaması

640×360 CPU ölçümünde temel hat yaklaşık 38 FPS, hava modeli yaklaşık 1,7 FPS işledi. Hava modeli kayıtlı videoda çalışır; bu ölçümde gerçek zamanlı değildir. Videoda kareler hizalanır ve öneri 3 karede aynı yerde görülünce onaylanır; doğal arazi videosunda öneri kayması 9,2 pikselden 3,2 piksele indi. Klasik yöntem bu videoda durgun suyu da önerdi, eğitilmiş model ise su ve çatı önermeden çoğu karede öneriden kaçındı. Çıktı kareleri, otomatik testler, temiz kurulum ve dosya özetleri ayrıca denetlenir.

## 9. Kapsam ve sonraki fiziksel kabul

Çalışan ürün; kayıtlı veride başlangıç alanı ve rota öneren bir yazılım prototipidir. Fiziksel kabul için ölçülmüş rover sınırları, sensör doğruluğu ve gerçek arazi deneyi gerekir. Drone uçuş kontrolü veya yarışma sertifikasyonu iddiası yoktur.

## Mars verisiyle gösterim

- Arayüzde "Canlı video (Mars)" → "Oynat ve analiz et": Ingenuity'nin Mars'taki gerçek uçuşunda (iniş kısmı çıkarılmış, 25 s) saniye saniye aday ve onaylı başlangıç alanı (YOLO kapalıyken 50 analizin 33'ü onaylı); video bitince 5 uygun alan örneği.
- "Fotoğraf analizi (Mars benzeri)" → "Bütün örnekleri analiz et": renkli elenen riskli alanlar ve kayalardan uzak, metre ölçekli en iyi 3 aday.
- "Derin öğrenme" → "Potsdam 1" → "İki yöntemi karşılaştır": klasik yöntemin birinci önerisi çatıda, modelle birlikte yolda. Seçilmiş örnektir; 36 test kesitinin tamamında klasik yöntem 32 öneri verdi (15'i çatıya değiyor), modelle birlikte 10 öneri çıktı (10'u da yol veya beton).
- Ek: "Dünya örneği" → AGT-CV doğal arazi karesinde aynı sistem; araçlar (YOLO), ağaç gölgeleri ve su elenir, çayır alanında aday önerilir.
- "Fotoğraf analizi" altında "Doğruluk kontrolü" paneli: 25 parçada görüntüden yapılan en iyi öneri yükseklik verisine göre 25/25 güvenli; rastgele seçimde bu oran %70.
- `outputs/cinder_lake_result_c454100_3907030/selection.png`: kraterli analog sahada 2 cm DEM ile Husky için başlangıç alanı ve kraterleri dolaşan 25,75 m rota.
- Hata modu ve düzeltmesi: helikopter gölgesi önce düz alan sanıldı; gölge koruması eklendi.

## Gösterim sırası

1. `python -m streamlit run demo_app.py`: arayüzü aç. Önce canlı Mars videosunu oynat, sonunda çıkan uygun alan örneklerini göster; ardından fotoğraf analizinde Mars ve Mars benzeri örnekleri topluca analiz et.
2. `outputs/delivery_2026-12/report.html`: ölçümleri ve kabul kayıtlarını aç.
3. `outputs/distance_selected_latest/selection.png`: sarı ayak izi, turkuaz rota ve çıkışı göster.
4. `outputs/distance_real/report.html`: 5 metre kabulü ile 20 metre reddini karşılaştır.
5. `outputs/video_delivery/report.html`: aynı video üzerinde hızları ve çıktı videolarını göster.
6. İnternetsiz canlı tekrar için `scripts/run_demo.py --output-dir outputs/presentation_demo` komutunu proje Python ortamında çalıştır.

## Kısa sorular

- **Drone roverı mı taşıyor?** Hayır, drone görüntüsü başlangıç alanı kararına girdi sağlıyor.
- **Kamera hareketli olabilir mi?** Evet, kayıtlı videoda ardışık kareler hizalanır ve öneri ancak birkaç karede aynı yerde görülünce onaylanır. Dünya koordinatında izleme/SLAM uygulanmaz. Metre tabanlı görev eşleşen raster girdileri kullanır.
- **Tek RGB görüntüden eğim bulunuyor mu?** Fiziksel eğim iddia edilmez; metre tabanlı değerlendirme yükseklik verisi ister.
- **Hiç uygun alan yoksa?** Sistem öneri vermeyerek hangi koşulların başarısız olduğunu kaydeder.
- **Yarışmaya hazır mı?** Görev kapsamı yazılımda sürümlüdür; fiziksel saha kabulü ve organizatör onayı yapılmadı.
