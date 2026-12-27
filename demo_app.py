"""RoverSafe sunum arayüzü: Mars yüzeyinde rover başlangıç alanı seçimi.

Senaryo (ERC/URC'den esinlenen): görev başlamadan önce drone araziyi kuşbakışı tarar ve
rover'ın bırakılıp göreve başlayacağı en uygun düz, engelsiz alanı önerir.

Dört sekme vardır:
1. Canlı video: Ingenuity helikopterinin Mars'ta çektiği seyir videosu oynarken saniye saniye analiz;
   video bitince uygun alan örnekleri.
2. Fotoğraf analizi: Mars ve Mars benzeri (Cinder Lake analog sahası) kuşbakışı görüntüler.
3. Dünya örneği: farklı yerlerde çekilmiş drone görüntüleri.
4. Derin öğrenme: aynı Potsdam görüntüsünde klasik yöntem ile eğitilmiş modelin karşılaştırması.

Çalıştırma:  .\\.venv\\Scripts\\python.exe -m streamlit run demo_app.py
Veri hazırlığı: scripts/download_ingenuity_navcam.py, scripts/prepare_mars_demo.py ve
scripts/prepare_demo_samples.py (bkz. docs/KULLANIM.md).
"""

from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from roversafe.configuration import load_config  # noqa: E402
from roversafe.ground_scale import GroundScale  # noqa: E402
from roversafe.landing_score import ScoringConfig  # noqa: E402
from roversafe.obstacle_detection import ObstacleConfig  # noqa: E402
from roversafe.pipeline import process_frame  # noqa: E402
from roversafe.risk_overlay import LABELS_TR, COLORS_BGR, fractions, render_risk, risk_layers, top_candidates  # noqa: E402

RUNS = ROOT / "outputs" / "app_runs"
MARS_VIDEO = Path(os.environ.get("ROVERSAFE_DEMO_VIDEO", ROOT / "data/videos/ingenuity_mars_flight6.avi"))
MARS_SAMPLES = ROOT / "data/samples/mars"
EARTH_SAMPLES = ROOT / "data/samples/earth"
POTSDAM_SAMPLES = ROOT / "data/samples/potsdam"
VALIDATION = ROOT / "outputs/cinder_lake_validation"
STATUS_TR = {"selected": "Öneri verildi", "no_candidate": "Uygun aday yok",
             "below_min_score": "Puan eşiğin altında", "not_scored": "Puanlanmadı"}
CONSENSUS_TR = {"confirmed": "Onaylı (kararlı)", "tentative": "Aday (henüz onaysız)", "none": "Öneri yok"}
SAMPLE_NAMES = {
    "ingenuity_ucus6_kare005": "Mars, Ingenuity 6. uçuş: kayalık ve çatlaklı zemin",
    "ingenuity_ucus6_kare035": "Mars, Ingenuity 6. uçuş: kum ve dağınık taşlar",
    "ingenuity_ucus6_kare065": "Mars, Ingenuity 6. uçuş: açık düzlük",
    "cinder_lake_kayalik_bati": "Mars analoğu (Cinder Lake): yoğun kaya alanı",
    "cinder_lake_krater_alani": "Mars analoğu (Cinder Lake): krater alanı",
    "cinder_lake_kaya_kumeleri": "Mars analoğu (Cinder Lake): kaya kümeleri",
    "cinder_lake_karisik_arazi": "Mars analoğu (Cinder Lake): karışık arazi",
    "agt_cv_cayir_alani": "Dünya (AGT-CV): çitli çayır ve ağaçlar",
    "agt_cv_cayir_ve_yol": "Dünya (AGT-CV): çayır, yol ve gölgeler",
    "agt_cv_citi_alan": "Dünya (AGT-CV): çayır, araç ve binalar",
    "agt_cv_agaclik_ve_cayir": "Dünya (AGT-CV): ağaçlık ve çayır",
    "agt_cv_kamyon_ve_cayir": "Dünya (AGT-CV): çayır, yol ve kamyon",
    "agt_cv_yol_ve_kamyon": "Dünya (AGT-CV): yol kenarı ve kamyon",
    "drone_bahce_ve_yol": "Dünya (Kaggle Drone): bahçe ve taş yol",
    "drone_cadde_ve_araclar": "Dünya (Kaggle Drone): cadde ve araçlar",
    "drone_bicilmis_cim": "Dünya (Kaggle Drone): çim alan",
    "drone_yesil_alan": "Dünya (AeroScapes): yeşil alan ve yol",
    "ingenuity_ucus6_kare020": "Mars, Ingenuity 6. uçuş: 20. kare",
    "ingenuity_ucus6_kare050": "Mars, Ingenuity 6. uçuş: 50. kare",
    "ingenuity_ucus6_kare080": "Mars, Ingenuity 6. uçuş: 80. kare",
    "cinder_lake_taslik_guney_bati": "Mars analoğu (Cinder Lake): güneybatı",
    "cinder_lake_orta_alan": "Mars analoğu (Cinder Lake): orta alan",
    "potsdam_1_cati_ve_yol": "Potsdam 1: düz çatı ve cadde",
    "potsdam_2_cadde_ve_catilar": "Potsdam 2: cadde ve çatılar",
    "potsdam_3_meydan": "Potsdam 3: meydan",
    "potsdam_4_park_eden_araclar": "Potsdam 4: park etmiş araçlar",
    "potsdam_5_oneri_yok": "Potsdam 5: modelin öneri vermediği yer",
}

# Fotoğraf sekmeleri: Mars örnekleri ve Dünya'dan ek örnek.
PHOTO_SETS = {
    "mars": {
        "folder": MARS_SAMPLES, "key": "",
        "title": "Fotoğraf analizi: Mars ve Mars benzeri arazi",
        "caption": "Örnekler: NASA Ingenuity seyir kamerası (gerçek Mars) ve USGS Cinder Lake krater alanı yükseklik "
                   "verisinden üretilmiş Mars tonlu gölgelendirme (Mars analoğu arazi).",
    },
    "earth": {
        "folder": EARTH_SAMPLES, "key": "earth_",
        "title": "Dünya örneği: farklı yerlerde drone görüntüleri",
        "caption": "Örnekler: AGT-CV (Drexel Üniversitesi) nehir kenarı kaydı, Kaggle Drone ve AeroScapes veri setleri. "
                   "Bu sekmede yalnız klasik yöntem çalışır. Ölçek bilinmediği için rover kutusu piksel "
                   "boyutuyla aranır.",
    },
}

CLASSIC_PROFILE = "Klasik görüntü işleme (önerilen)"
DROP_ERROR_M = 1.0  # Drone'un rover'ı hedeften en fazla 1 m sapmayla bırakacağı varsayılır (proje varsayımı).
PROFILES = {
    CLASSIC_PROFILE: None,
    "Eğitilmiş hava modeli (Dünya verisiyle eğitildi)": "configs/surface_dense_aerial.json",
}


def available_profiles():
    names = []
    for name, config in PROFILES.items():
        if config is None:
            names.append(name)
            continue
        try:
            surface = load_config(ROOT / config)["surface_config"]
        except (OSError, ValueError):
            continue
        paths = [surface.model_path] + ([surface.encoder_path] if surface.encoder_path else [])
        if all((ROOT / path).is_file() for path in paths):
            names.append(name)
    return names


def yolo_available():
    if not (ROOT / "models/yolo11n.pt").is_file():
        return False
    from importlib.util import find_spec
    return find_spec("ultralytics") is not None


@st.cache_resource(show_spinner="Model yükleniyor…")
def frame_options(profile, use_yolo):
    """Model nesneleri bir kez yüklenir; her karede yeniden okunmaz."""
    options = {"scoring_config": ScoringConfig()}
    config = PROFILES[profile]
    if config is not None:
        from roversafe.surface_classification import SurfacePredictor
        options["surface_predictor"] = SurfacePredictor(load_config(ROOT / config)["surface_config"])
    if use_yolo:
        from roversafe.obstacle_detection import YOLOObstacleDetector
        options["obstacle_detector"] = YOLOObstacleDetector(ObstacleConfig())
    return options


def new_run(kind):
    path = RUNS / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{kind}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def list_samples(folder=MARS_SAMPLES):
    return sorted(p for p in folder.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def sample_name(path):
    return SAMPLE_NAMES.get(path.stem, path.stem)


def sample_scales(folder=MARS_SAMPLES):
    """Örnek adı -> metre/piksel (sources.json)."""
    path = folder / "sources.json"
    if not path.is_file():
        return {}
    return {Path(item["file"]).stem: item["ground_resolution_m"]
            for item in json.loads(path.read_text(encoding="utf-8")) if item.get("ground_resolution_m")}


def video_scale(source):
    path = Path(source).with_suffix(".json")
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("ground_resolution_m")


def scaled_options(profile, use_yolo, metres_per_pixel, drop_error_m):
    """Model nesneleri önbellekten; ölçek biliniyorsa rover ve paylar metreden piksele çevrilir."""
    options = dict(frame_options(profile, use_yolo))
    if metres_per_pixel:
        options.update(GroundScale(metres_per_pixel, drop_error_m=drop_error_m).frame_options())
    return options


def scale_caption(metres_per_pixel, drop_error_m):
    if not metres_per_pixel:
        return "Ölçek bilinmiyor: rover kutusu varsayılan piksel boyutuyla aranır."
    scale = GroundScale(metres_per_pixel, drop_error_m=drop_error_m).describe()
    return (f"Ölçek {metres_per_pixel:.3f} m/piksel: rover 0,99 × 0,67 m = {scale['rover_px'][0]} × "
            f"{scale['rover_px'][1]} piksel; her yanda 0,20 m güvenlik + {drop_error_m:.1f} m bırakma payı "
            f"= {scale['margin_px']} piksel.")


# ---------------------------------------------------------------- canlı video

def show_highlights(highlights):
    st.subheader("Uygun alan örnekleri")
    if not highlights:
        st.info("Bu oynatmada onaylı başlangıç alanı oluşmadı.")
        return
    st.write("Videonun farklı bölümlerinden, birkaç analizde doğrulanmış (onaylı) en yüksek puanlı başlangıç alanları. "
             "Yeşil kutu rover'ın bırakılacağı önerilen alanı gösterir.")
    columns = st.columns(len(highlights))
    for column, item in zip(columns, highlights):
        column.image(rgb(item["image"]), caption=f"t = {item['time_s']:.1f} s · puan {item['score']:.3f}",
                     width="stretch")


def live_tab(profile, use_yolo, drop_error_m):
    st.subheader("Canlı video: Mars'ta drone keşfi")
    st.write("NASA Ingenuity helikopterinin 6. uçuşunda (sol 91) aşağı bakan seyir kamerasıyla çektiği gerçek Mars "
             "görüntüleri. Video oynarken drone her analizde rover için en uygun başlangıç alanını arar. "
             "**Yeşil kutu** birkaç analizde doğrulanmış (onaylı) alan, **sarı kutu** henüz onaysız adaydır. "
             "Video bitince uygun alan örnekleri aşağıda gösterilir.")
    with st.expander("Başka bir video kullan"):
        upload = st.file_uploader("Kuşbakışı video yükle", type=["avi", "mp4"])
    if upload is None and not MARS_VIDEO.is_file():
        st.warning("Mars videosu bulunamadı. Önce `scripts/download_ingenuity_navcam.py`, ardından "
                   "`scripts/prepare_mars_demo.py` çalıştırın (docs/KULLANIM.md).")
        return
    c1, c2 = st.columns(2)
    rate = c1.slider("Saniyedeki analiz sayısı", 0.5, 8.0, 2.0, 0.5)
    speed = c2.select_slider("Oynatma hızı", options=[0.5, 1.0, 2.0], value=1.0)
    if upload is None:
        st.caption(scale_caption(video_scale(MARS_VIDEO), drop_error_m) + " Dış kutu bırakma alanı, iç kutu rover'dır.")
    if PROFILES[profile] is not None:
        st.caption("Eğitilmiş model CPU'da kare başına birkaç saniye sürebilir; oynatma analiz hızına yavaşlar.")
    if st.button("Oynat ve analiz et", type="primary", key="run_live"):
        source = MARS_VIDEO
        if upload is not None:
            source = new_run("live") / ("input" + Path(upload.name).suffix.lower())
            source.write_bytes(upload.getvalue())
        st.session_state["live"] = play(source, profile, use_yolo, rate, speed,
                                        video_scale(source) if upload is None else None, drop_error_m)
    result = st.session_state.get("live")
    if result:
        timeline = result["timeline"]
        confirmed = sum(row["stable"] == "confirmed" for row in timeline)
        st.success(f"{len(timeline)} analiz yapıldı; {confirmed} analizde onaylı başlangıç alanı vardı.")
        show_highlights(result["highlights"])
        with st.expander("Analiz zaman çizelgesi"):
            st.dataframe([{"Zaman (s)": row["time_s"], "Karar": STATUS_TR.get(row["status"], row["status"]),
                           "Kararlı öneri": CONSENSUS_TR[row["stable"]], "Destek": row["support"],
                           "Puan": row["score"]} for row in timeline], hide_index=True, width="stretch")


def play(source, profile, use_yolo, rate, speed, metres_per_pixel=None, drop_error_m=1.0):
    from roversafe.live_analysis import LiveAnalyzer, iterate_video
    analyzer = LiveAnalyzer(scaled_options(profile, use_yolo, metres_per_pixel, drop_error_m), analyses_per_second=rate)
    view = st.empty()
    slots = [column.empty() for column in st.columns(4)]
    note = st.empty()
    started = time.perf_counter()
    state = None
    for time_s, image, _ in iterate_video(source):
        rendered, state = analyzer.step(image, time_s)
        wait = time_s / speed - (time.perf_counter() - started)
        if wait > 0:
            time.sleep(wait)
        view.image(rgb(rendered), width="stretch")
        stable = state.consensus
        slots[0].metric("Video zamanı", f"{time_s:.1f} s")
        slots[1].metric("Son analiz", STATUS_TR.get(state.status, state.status))
        slots[2].metric("Kararlı öneri", CONSENSUS_TR[stable["status"]], f"destek {stable['support']}")
        slots[3].metric("Analiz süresi", f"{state.analysis_seconds:.2f} s")
        lag = (time.perf_counter() - started) - time_s / speed
        note.caption("Analiz oynatmadan yavaş; video yavaşladı." if lag > 1 else "Gerçek zamanlı oynatılıyor.")
    if state is None:
        st.error("Videodan kare okunamadı.")
        return None
    return {"timeline": list(state.timeline), "highlights": analyzer.highlights(5)}


# ---------------------------------------------------------------- fotoğraf analizi

def analyse(image, options):
    frame = process_frame(image, **options)
    return frame, render_risk(frame)


def legend():
    swatches = " ".join(
        f"<span style='background:rgb{tuple(reversed(COLORS_BGR[name]))};opacity:.75;padding:0 .6em;"
        f"border-radius:3px'>&nbsp;</span> {LABELS_TR[name]}" for name in COLORS_BGR)
    st.markdown(swatches + " &nbsp; · &nbsp; <b>1</b> en güvenli öneri, <b>2–3</b> diğer adaylar",
                unsafe_allow_html=True)


def candidate_table(frame, metres_per_pixel):
    rows = []
    for rank, item in enumerate(top_candidates(frame, 3), start=1):
        row = {"Sıra": rank, "Merkez (px)": f"{item['center'][0]}, {item['center'][1]}", "Puan": round(item["score"], 3)}
        if metres_per_pixel:
            row["Engele en yakın mesafe (m)"] = round(item["clearance_px"] * metres_per_pixel, 2)
        else:
            row["Engele en yakın mesafe (px)"] = round(item["clearance_px"], 1)
        rows.append(row)
    return rows


def validation_panel():
    summary_path = VALIDATION / "summary.json"
    with st.expander("Doğruluk kontrolü: öneriler gerçekten düz mü? (Cinder Lake yükseklik verisi)"):
        if not summary_path.is_file():
            st.info("Sonuç yok. `python scripts/evaluate_cinder_lake.py` ile üretilir.")
            return
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        st.write(f"Sahanın {data['tiles']} parçasında sistem yalnız görüntüye bakarak alan önerdi; öneriler 2 cm'lik "
                 "yükseklik verisinden çıkarılan eğim (≤10°), pürüzlülük (≤2 cm) ve basamak (≤5 cm) haritasıyla "
                 "kontrol edildi.")
        cols = st.columns(3)
        cols[0].metric("En iyi öneri güvenli", f"%{100 * data['best_safe_rate']:.0f}")
        cols[1].metric("İlk 3 aday güvenli", f"%{100 * data['top3_safe_rate']:.0f}")
        cols[2].metric("Rastgele seçim güvenli", f"%{100 * data['random_safe_rate_mean']:.0f}")
        st.markdown("**Beyaz:** yükseklik ölçümüne göre güvensiz yer (eğimli, pürüzlü veya basamaklı).  \n"
                    "**Yeşil kutu (1):** sistemin birinci önerisi. Beyaza değmiyorsa kontrolü geçmiştir.")
        # Kontrol edilen 25 parçadan üç örnek: solda karar, sağda aynı yerin yükseklik kontrolü.
        for number, title in ((1, "Kayalık sırt ve krater"), (2, "Kaya kümeleri"), (3, "Krater ve çukur")):
            decision, check = (VALIDATION / f"example_{number}_{name}.png" for name in ("decision", "check"))
            if decision.is_file() and check.is_file():
                st.markdown(f"**Örnek {number}: {title}**")
                left, right = st.columns(2)
                left.image(str(decision), width="stretch", caption="Sistemin kararı (yalnız görüntüye bakar)")
                right.image(str(check), width="stretch", caption="Yükseklik kontrolü (beyaz = güvensiz)")
        st.caption("Görüntü aynı yükseklik verisinden üretildiği için bu test gerçek kamera görüntüsüne göre "
                   "kolaydır; sonuç üst sınıra yakın kabul edilmelidir.")


def photo_tab(profile, use_yolo, drop_error_m, kind="mars"):
    spec = PHOTO_SETS[kind]
    key = spec["key"]
    st.subheader(spec["title"])
    st.write("Kuşbakışı görüntüde kaya, krater kenarı, gölge ve pürüzlü alanlar elenir (renkli). Kalan düz alanlarda "
             "rover'ın kendisi, güvenlik payı ve drone'un bırakma hatası payı birlikte sığan en güvenli 3 nokta önerilir.")
    samples = list_samples(spec["folder"])
    scales = sample_scales(spec["folder"])
    if samples:
        st.caption(spec["caption"])
        st.image([rgb(cv2.resize(cv2.imread(str(p)), (240, 180))) for p in samples],
                 caption=[sample_name(p) for p in samples], width=150)
    upload = st.file_uploader("Kendi kuşbakışı görüntünü yükle", type=["png", "jpg", "jpeg"], key=f"{key}upload")
    upload_scale = st.number_input("Yüklenen görüntünün ölçeği (metre/piksel, 0 = bilinmiyor)", 0.0, 1.0, 0.0, 0.005,
                                   format="%.3f", key=f"{key}scale") if upload is not None else 0.0
    choice = st.selectbox("veya örnek seç", samples, format_func=sample_name, key=f"{key}choice") if samples else None
    c1, c2 = st.columns(2)
    run_one = c1.button("Analiz et", type="primary", key=f"{key}run_image")
    run_all = c2.button("Bütün örnekleri analiz et", key=f"{key}run_all", disabled=not samples)
    legend()
    if run_all:
        with st.spinner("Örnekler işleniyor…"):
            results = [(p, *analyse(cv2.imread(str(p)),
                                    scaled_options(profile, use_yolo, scales.get(p.stem), drop_error_m)))
                       for p in samples]
        columns = st.columns(min(4, len(results)))
        for index, (path, frame, rendered) in enumerate(results):
            best = frame.scoring.best
            columns[index % len(columns)].image(
                rgb(rendered), width="stretch",
                caption=f"{sample_name(path)} · {STATUS_TR.get(frame.scoring.status, frame.scoring.status)}"
                        + (f" · puan {best.score:.3f}" if best else ""))
    elif run_one:
        if upload is not None:
            image = cv2.imdecode(np.frombuffer(upload.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            scale = upload_scale or None
        elif choice:
            image = cv2.imread(str(choice))
            scale = scales.get(choice.stem)
        else:
            st.warning("Bir görüntü yükleyin veya örnek seçin.")
            image = scale = None
        if image is None:
            if upload is not None or choice:
                st.error("Görüntü okunamadı.")
        else:
            with st.spinner("İşleniyor…"):
                frame, rendered = analyse(image, scaled_options(profile, use_yolo, scale, drop_error_m))
            best = frame.scoring.best
            left, right = st.columns(2)
            left.image(rgb(image), caption="Girdi", width="stretch")
            right.image(rgb(rendered), caption="Elenen riskli alanlar ve en güvenli 3 aday", width="stretch")
            st.caption(scale_caption(scale, drop_error_m))
            share = fractions(risk_layers(frame))
            cols = st.columns(4)
            cols[0].metric("Karar", STATUS_TR.get(frame.scoring.status, frame.scoring.status))
            cols[1].metric("Puan", f"{best.score:.3f}" if best else "—")
            cols[2].metric("Elenen alan", f"%{100 * sum(share.values()):.0f}")
            cols[3].metric("Pürüzlü / kayalık", f"%{100 * share['rough']:.0f}")
            if best:
                st.dataframe(candidate_table(frame, scale), hide_index=True, width="stretch")
                with st.expander("En iyi önerinin puan bileşenleri"):
                    st.json({"merkez_px": best.center, "bileşenler": best.components, "ölçümler": best.measurements})
            st.caption("RGB görüntü görsel ön elemedir; hafif eğimleri tek başına göremez. Gerçek eğim için "
                       "yükseklik verisi (DEM) gerekir.")
    if kind == "mars":
        validation_panel()


def comparison_tab(use_yolo, drop_error_m):
    """Aynı görüntüyü iki yöntemle işler: yalnız klasik yöntem ve klasik yöntem + eğitilmiş model."""
    st.subheader("Derin öğrenme: eğitilmiş model ne katıyor?")
    st.write("Klasik yöntem yüzeyin düz olup olmadığına bakar, ne olduğunu bilmez; düz bir çatıyı da uygun sanabilir. "
             "Eğitilmiş model zemin türünü tahmin eder ve çatı, bitki gibi yerleri eler.")
    samples = list_samples(POTSDAM_SAMPLES)
    model_profile = next((name for name in available_profiles() if PROFILES[name] is not None), None)
    if not samples or model_profile is None:
        st.info("Potsdam örnekleri veya eğitilmiş model dosyası bulunamadı (docs/KULLANIM.md).")
        return
    st.caption("ISPRS Potsdam, 6_11 numaralı test karosu. Bu karo modelin eğitiminde ve eşik seçiminde kullanılmadı. "
               "Aşağıdakiler 36 test kesitinden **seçilmiş örneklerdir**, ortalama başarıyı göstermez.")
    st.image([rgb(cv2.resize(cv2.imread(str(p)), (200, 200))) for p in samples],
             caption=[sample_name(p) for p in samples], width=125)
    choice = st.selectbox("Örnek seç", samples, format_func=sample_name, key="potsdam_choice")
    legend()
    c1, c2 = st.columns(2)
    run_one = c1.button("İki yöntemi karşılaştır", type="primary", key="potsdam_compare")
    run_all = c2.button("Tümünü analiz et", key="potsdam_run_all")
    if run_one or run_all:
        scales = sample_scales(POTSDAM_SAMPLES)
        methods = (("Yalnız klasik yöntem", CLASSIC_PROFILE), ("Klasik yöntem + eğitilmiş model", model_profile))
        # Her örnek bir satırdır: solda klasik yöntem, sağda modelle birlikte.
        for path in (samples if run_all else [choice]):
            image = cv2.imread(str(path))
            st.markdown(f"**{sample_name(path)}**")
            for column, (title, profile) in zip(st.columns(2), methods):
                with column, st.spinner("İşleniyor…"):
                    frame, rendered = analyse(image, scaled_options(profile, use_yolo, scales.get(path.stem),
                                                                    drop_error_m))
                best = frame.scoring.best
                column.image(rgb(rendered), width="stretch",
                             caption=f"{title} · {STATUS_TR.get(frame.scoring.status, frame.scoring.status)}"
                                     + (f" · puan {best.score:.3f}" if best else ""))
        st.caption("Sağdaki kırmızı alana modelin elediği yerler de dahildir. Puanlar zemin türünü ölçmez; "
                   "önemli olan 1 numaralı kutunun nereye düştüğüdür.")
    with st.expander("36 test kesitinin tamamındaki sonuç"):
        st.write("Yalnız klasik yöntem 32 kesitte öneri verdi; 15'inin birinci önerisi çatıya değiyordu. Model eklenince "
                 "10 kesitte öneri çıktı ve 10'u da yol veya beton üzerindeydi. Model temkinlidir: 26 kesitte "
                 "hiç öneri vermedi. Ölçüm, YOLO açık ve bırakma payı 1,00 m ayarıyla yapıldı.")


def main():
    st.set_page_config(page_title="RoverSafe", layout="wide")
    st.title("RoverSafe: Mars yüzeyinde rover başlangıç alanı seçimi")
    st.write("Görev başlamadan önce drone engebeli araziyi kuşbakışı tarar ve rover'ın bırakılıp göreve "
             "başlayacağı en uygun düz, engelsiz alanı önerir. Senaryo ERC ve URC yarışmalarındaki drone keşif "
             "görevlerinden esinlenmiştir.")
    with st.sidebar:
        st.header("Ayarlar")
        profile = CLASSIC_PROFILE  # Eğitilmiş model yalnız "Derin öğrenme" sekmesinde kullanılır.
        use_yolo = st.checkbox("YOLO ile nesne tespiti (araç, insan vb.)", value=yolo_available(),
                               disabled=not yolo_available(),
                               help=None if yolo_available() else "models/yolo11n.pt veya ultralytics bulunamadı.")
        drop_error_m = DROP_ERROR_M
        st.caption("Rover: Husky A200 referans ölçüleri (0,99 × 0,67 m) ve 0,20 m güvenlik payı. "
                   "Hareket sınırları proje varsayımıdır.")
        sources = [folder / "sources.json" for folder in (MARS_SAMPLES, EARTH_SAMPLES, POTSDAM_SAMPLES)]
        if any(path.is_file() for path in sources):
            with st.expander("Veri kaynakları"):
                for path in sources:
                    if path.is_file():
                        st.json(json.loads(path.read_text(encoding="utf-8")), expanded=False)
    tabs = st.tabs(["Canlı video (Mars)", "Fotoğraf analizi (Mars benzeri)", "Dünya örneği", "Derin öğrenme"])
    with tabs[0]:
        live_tab(profile, use_yolo, drop_error_m)
    with tabs[1]:
        photo_tab(profile, use_yolo, drop_error_m)
    with tabs[2]:
        photo_tab(profile, use_yolo, drop_error_m, kind="earth")
    with tabs[3]:
        comparison_tab(use_yolo, drop_error_m)


if __name__ == "__main__":
    main()
