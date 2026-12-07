# RoverSafe sunum metni

## 1. Problem

Bir roverın göreve başlayacağı alan yalnız geniş görünmesiyle uygun sayılmaz. Engeller, eğim, rover boyutları ve çıkışa erişim birlikte değerlendirilmelidir. RoverSafe, drone görüntüsünü bu başlangıç alanı kararında kullanır.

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

640×360 CPU ölçümünde temel hat yaklaşık 38 FPS, hava modeli yaklaşık 1,7 FPS işledi. Hava modeli kayıtlı videoda çalışır; bu ölçümde gerçek zamanlı değildir. Çıktı kareleri, otomatik testler, temiz kurulum ve dosya özetleri ayrıca denetlenir.

## 9. Kapsam ve sonraki fiziksel kabul

Çalışan ürün; kayıtlı veride başlangıç alanı ve rota öneren bir yazılım prototipidir. Fiziksel kabul için ölçülmüş rover sınırları, sensör doğruluğu ve gerçek arazi deneyi gerekir. Drone uçuş kontrolü veya yarışma sertifikasyonu iddiası yoktur.

## Gösterim sırası

1. `outputs/delivery/report.html`: ölçümleri ve kabul kayıtlarını aç.
2. `outputs/distance_selected_latest/selection.png`: sarı ayak izi, turkuaz rota ve çıkışı göster.
3. `outputs/distance_real/report.html`: 5 metre kabulü ile 20 metre reddini karşılaştır.
4. `outputs/video_delivery/report.html`: aynı video üzerinde hızları ve çıktı videolarını göster.
5. İnternetsiz canlı tekrar için `scripts/run_demo.py --output-dir outputs/presentation_demo` komutunu proje Python ortamında çalıştır.

## Kısa sorular

- **Drone roverı mı taşıyor?** Hayır, drone görüntüsü başlangıç alanı kararına girdi sağlıyor.
- **Kamera hareketli olabilir mi?** Kayıtlı videonun kareleri işlenir; hareketli kameradan dünya koordinatında izleme/SLAM uygulanmaz. Metre tabanlı görev eşleşen raster girdileri kullanır.
- **Tek RGB görüntüden eğim bulunuyor mu?** Fiziksel eğim iddia edilmez; metre tabanlı değerlendirme yükseklik verisi ister.
- **Hiç uygun alan yoksa?** Sistem öneri vermeyerek hangi koşulların başarısız olduğunu kaydeder.
- **Yarışmaya hazır mı?** Görev kapsamı yazılımda sürümlüdür; fiziksel saha kabulü ve organizatör onayı yapılmadı.
