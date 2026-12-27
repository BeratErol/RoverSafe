# Yarışma koşulları ve referans rover

## Kapsam eşleştirmesi

| Bağlam | Doğrulanan kaynak | RoverSafe karşılığı |
| --- | --- | --- |
| ERC Traverse | [ERC resmî dosya alanındaki kurallar, Rev.3](https://drive.google.com/file/d/1eMiUwws_7kugarypcZ06cwV4LhNhMauv/view), §5.2.2 ve §7.3.2 | Organizatör verileriyle sabit başlangıç ve rota ön analizi; canlı drone keşfi varsayılmaz |
| ERC Droning | Aynı belge, §7.3.2.2 | Otomatik hassas drone inişi; rover başlangıç alanı seçimiyle aynı görev değildir |
| URC Delivery | [URC 2026 resmî Q&A](https://urc.marssociety.org/home/about-urc/history/urc2026/urc2026-qa), Rover Q9 | Drone görüntülerinin arazi analizinde kullanılabileceği ilgili görev bağlamı |
| URC Autonomy | [URC 2027 resmî Q&A](https://urc.marssociety.org/home/requirements-guidelines/qa), Autonomy Q17, Q20, Q25 | Doğal arazide rota analizi, olası DEM/GeoTIFF girdisi ve keşif görüntülerini ayrı değerlendirme |

ERC Rev.3, drone kullanımını Droning alt göreviyle sınırlar. Droning görevi belirli işaretlere hassas iniş içerir; drone ile rover bırakılması değildir. Bölgesel jeoloji çalışmasındaki Mars iniş sahası seçimi de ayrı bir analizdir. Dünya ortofotosundaki bir örnek, bu bilimsel raporun otomatik tamamlandığı anlamına gelmez. Resmî web sitesindeki kısa görev özeti Rev.3'ün ayrıntıları yerine kullanılmaz.

URC sürümleri aynı kabul edilmez: 2026 Q&A drone kullanımını Delivery ile sınırlar. 2027 Q&A, Autonomy sırasında astronota yardım bağlamında keşif dronunu ayrıca açıklar; operatör ve otonomi koşulları vardır. DEM'in kamuya sunulması garanti edilmez. Buradan bütün görevlerde serbest uçuş veya başlangıç yerini değiştirme hakkı çıkarılmaz.

## Proje senaryosu

Aralık 2026 itibarıyla ilgili kurallar:

- [URC Delivery Mission parkur kuralları](https://sites.google.com/a/marssociety.org/urc/home/requirements-guidelines/delivery-mission-course): drone parkurun her yerini, her aşamada keşfedebilir; ulaşılamayan yükseltideki tabelayı okuma görevi (3a) vardır; enkaz taşıyamaz; her kalkış için izin ve görüş hattındaki gözcü gerekir.
- [URC Q&A](https://sites.google.com/a/marssociety.org/urc/home/requirements-guidelines/qa): 2026'da drone yalnız Delivery görevinde kullanılabilir (Rover Q9); takımlar bulabildikleri LIDAR, fotoğraf ve haritaları algoritmalarında kullanabilir (Rover Q10).
- ERC: drone bilim görevindedir; rover'ın ulaşamadığı yerlerden tam otonom görüntü toplar ve sonda tanıma gibi işler yapar ([ERC 2023 değişiklikleri](https://roverchallenge.eu/?p=9126), [FHNW ERC takımı notları](https://www.fhnw.ch/plattformen/erc-rover/tag/drone/)).

Sonuç: iki yarışmada da drone **keşif ve görüntü toplama** aracıdır; rover'ın başlangıç noktasını organizatör belirler. RoverSafe'in "drone keşif görüntüsünden rover bırakma/başlangıç alanı önerisi" senaryosu bu keşif rolünün Mars benzeri arazide bir uzantısıdır ve yarışmadan esinlenen bir görev tanımıdır; yarışma kuralı değildir. Arayüz bu nedenle Mars (Ingenuity) ve Mars analoğu (Cinder Lake) verisini öne çıkarır; Dünya görüntüleri ayrı sekmelerdedir.

## Kod içindeki denetim

Manifestte `competition_context` bulunmadığında çıktı `research_only` olarak işaretlenir. Kullanılabilecek bağlam örnekleri `configs/competition_contexts.json` içindedir. Yarışma bağlamında sabit başlangıç değerlendirmesi esas alınır. `select_within_zone` için kullanıcı açık organizatör yetki kaynağı belirtmelidir; bu beyan yazılım tarafından doğrulanmış izin sayılmaz.

`roversafe/competition_context.py`, yanlış görev/sürüm ve desteklenmeyen canlı drone bağlamlarını reddeder. Başarılı kontrol `rule_screening_passed` durumunu üretir; `competition_approval` daima false kalır. Bu modül görev kapsamı kontrolüdür, tüm kuralların uygunluk denetimi veya uçuş kontrolü değildir.

## Yayımlanmış referans rover

`configs/rover_husky_a200.json`, [Clearpath Husky A200 üretici kılavuzundaki](https://docs.clearpathrobotics.com/docs_robots/outdoor_robots/husky/a200/user_manual_husky/) 0,67 m en ve 0,99 m boyu kullanır. Bu A200 temel modelidir; Observer/A300 boyutlarıyla karıştırılmaz. Üretici 0,13 m yerden yükseklik, 45° tırmanma ve 30° yan eğim değerleri yayımlar. Yük, zemin ve yönelim koşulları ayrıca önemlidir.

RoverSafe'in 10° eğim, 0,02 m pürüzlülük, 0,05 m yerel yükseklik aralığı ve 0,20 m çevre payı değerleri **proje varsayımlarıdır**. Bunlar üretici tarafından doğrulanmış çalışma sınırları olarak sunulmaz. Yerden yükseklik basamak tırmanma kapasitesi değildir. Profilin tamamı gerçek araçla ölçülmediğinden `verified: false` korunur; boyutların üretici kaynağı ayrıca kayıtlıdır.

Referans profille tekrar üretim:

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py --rover-profile configs/rover_husky_a200.json --output-dir outputs/husky_demo
```

Komut, 0,05 m ızgarada iki rota yöntemini ve 12 sentetik kabul senaryosunu aynı referans profille çalıştırır. Bu, yayımlanmış boyutlarla yazılım kontrolüdür; fiziksel saha deneyi değildir.
