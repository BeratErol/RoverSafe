# Açık rover projelerinden tasarım kararları

## İncelenen birincil kaynaklar

| Kaynak | Doğrulanan yaklaşım | RoverSafe'e etkisi |
| --- | --- | --- |
| [RoboJackets URC Perception](https://github.com/RoboJackets/urc-software/blob/master/urc_perception/README.md) | Nokta bulutundan yükseklik ızgarası, eğim/pürüzlülük maliyeti ve maliyet genişletme | Arazi ölçütlerini rota maliyetine dönüştürme |
| [RoboJackets URC Path Planning](https://github.com/RoboJackets/urc-software/blob/master/urc_path_planning/README.md) | Geçilebilirlik haritası üzerinde mesafe ve hücre maliyetiyle ağırlıklı A*; planlama ve sürüş ayrı | Engelleri dışladıktan sonra uygun rotalar arasında maliyet karşılaştırma; rota çıktısı sürüş komutu değildir |
| [ETH Traversability Estimation](https://github.com/leggedrobotics/traversability_estimation) | Yükseklik haritasında eğim, pürüzlülük, basamak filtreleri; tek ayak izi ve ayak izi dizisi kontrolü | Merkez pikseli yerine roverın kapladığı alanı ve rotanın tamamını değerlendirme |
| [İTÜ DroneSim26_ws](https://github.com/itu-rover/DroneSim26_ws) | Gazebo drone simülasyonu ve kontrol başlatma örnekleri | Sonraki kamera/simülasyon bağlantısı için başvuru; doğrudan başlangıç alanı seçimi doğrulanmadı |
| [Team R3 / ros-rover](https://github.com/danielsnider/ros-rover) | URC için açık sistem mimarisi ve ROS paketlerine yönlendirme | Algılama, konumlandırma, planlama ve kontrol sorumluluklarını ayırma |

Bu kaynaklar yöntem ve mimari başvurusudur. Depolardaki kod RoverSafe'e kopyalanmadı; ROS/Gazebo bağımlılığı eklenmedi. Tablodaki çalışmaların bir kısmı rover üzerindeki LiDAR/depth verisini kullanır. Drone RGB görüntüsüne aynı fiziksel bilgiyi sağlıyormuş gibi davranılmaz.

EPFL ERC_NAV ve bazı diğer depolar arama sonuçlarında bulundu; doğrudan sayfa erişimiyle içerikleri doğrulanamadığı için uygulama gerekçesine dahil edilmedi.

## Yarışma kapsamı

[ERC Rev.3 kuralları](https://drive.google.com/file/d/1eMiUwws_7kugarypcZ06cwV4LhNhMauv/view), drone kullanımını Droning alt göreviyle sınırlar ve işaretlere hassas drone inişini tanımlar. Eski web görev özetindeki fotoğraf anlatımı bu ayrıntılı kuralların yerine kullanılmaz. RoverSafe bu görevin tamamlandığını iddia etmez; Traverse için verilen başlangıç ve organizatör verileriyle ön analiz kapsamını korur.

[URC 2026 Q&A](https://urc.marssociety.org/home/about-urc/history/urc2026/urc2026-qa) drone kullanımını Delivery ile sınırlar. [URC 2027 Q&A](https://urc.marssociety.org/home/requirements-guidelines/qa), Autonomy görevinde keşif drone kullanımını ayrıca açıklar. Sürüm ve görev ayrımı kodda kontrol edilir. Kaynak maddeleri ve sınırlar [yarışma kapsamı belgesindedir](YARISMA_UYUMU.md). GitHub'daki bir takım uygulaması resmî görev zorunluluğu veya yarışma onayı yerine geçmez.

## Uygulanan rota maliyeti

Zorunlu koşullar önce uygulanır: bilinen yükseklik, uygun zemin, izinli alan, tespit edilen engellerin dışı, roverın eğim/pürüzlülük/yerel yükseklik sınırları ve dairesel hareket açıklığı. Maliyet hesabı bu koşulları gevşetmez.

Her uygun merkez için:

1. Eğim, pürüzlülük ve yerel yükseklik aralığı rover sınırlarına bölünüp 0–1'e sınırlandırılır.
2. Sırasıyla 0,5 / 0,3 / 0,2 ağırlıklarıyla arazi şiddeti hesaplanır. Bunlar örnek mühendislik ağırlıklarıdır.
3. Dairesel rover ayak izi ve hücre köşesi payı içindeki en yüksek şiddet alınır.
4. Engel/sınır yakınlığı, gereken rover yarıçapının kullanılabilir açıklığa oranıyla hesaplanır.
5. Hücre maliyeti `1 + terrain_weight * severity + clearance_weight * proximity` olur.

Bir kenarın maliyeti metre cinsinden mesafe ile iki uç hücrenin ortalama maliyetinin çarpımıdır. Maliyetler en az 1 olduğu için metre tabanlı Manhattan kestirimi A* için alt sınır olarak kalır. Dört komşu kullanılır; çapraz köşelerden geçiş yoktur. Bu uygulama RoboJackets'ın birebir yeniden üretimi değildir.

`shortest` modu geometrik uzunluğu, `terrain_cost` modu ağırlıklı maliyeti en aza indirir. Başlangıç alanının puanlaması değişmez; rota seçilen başlangıçtan hesaplanır. Uzunluğu daha büyük bir rota daha düşük arazi maliyetine sahip olabilir. Ağırlıklı maliyet enerji tüketimi veya güvenlik olasılığı değildir. Araç dinamiği ve tekerlek yönelimi bu modelde yoktur.

## Sürümün tamamlanma sınırı

Kaynak koddan kurulum, görüntü/video analizi, metre tabanlı görev, engel/zemin modülleri, zorunlu koşullar, iki rota yöntemi, coğrafi çıktılar, toplu deney, çevrimdışı demo ve otomatik kontroller yazılım sürümünün kapsamıdır. `scripts/run_demo.py` bu kapsamın tekrarlanabilir demosunu üretir. `scripts/build_release.py` kaynakları özetleriyle paketler; paket model veya veri içermediğini açıkça kaydeder.

Gerçek rover profili, doğal yarışma arazisinde algılama başarısı, sensör doğruluğu, saha testi ve organizatörün izinleri doğrulanmadan fiziksel/yarışma hazırlığı tamamlanmış sayılmaz. Bu girdiler kodla veya başka bir takımın videosuyla varsayımsal olarak doldurulmaz.
