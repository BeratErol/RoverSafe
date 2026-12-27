"""Sunum arayüzü için Mars verilerini hazırlar.

1. Ingenuity videosundan iniş (alçalma) karelerini çıkarır. Kural sabittir: NASA görüntü
   kimliği `...LUJ` ile biten seyir kareleri tutulur; iniş sırasında çekilen `...A0J` kareleri
   ve sonrası atılır. Böylece video, helikopterin gölgesinin büyüdüğü iniş anı olmadan biter.
2. Fotoğraf analizi için Mars ve Mars benzeri kuşbakışı örnekler üretir:
   - Ingenuity seyir karelerinden birkaç tanesi (gerçek Mars yüzeyi, gri tonlu),
   - USGS Cinder Lake krater alanı DEM'inden kızıl tonlu gölgelendirme kesitleri
     (kayalık, kraterli analog arazi; renk yalnız görselleştirme içindir).

Girdi: `scripts/download_ingenuity_navcam.py` çıktısı ve Cinder Lake DEM kesiti.
Çıktı: `data/videos/ingenuity_mars_flight6.avi` (+ .json) ve `data/samples/mars/*.png`.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# Cinder Lake kesitleri: (sol, üst, kenar) DEM penceresinin oranı olarak.
CINDER_CROPS = {
    "cinder_lake_kayalik_bati": (0.05, 0.40, 0.30),
    "cinder_lake_krater_alani": (0.55, 0.05, 0.30),
    "cinder_lake_kaya_kumeleri": (0.55, 0.68, 0.30),
    "cinder_lake_karisik_arazi": (0.25, 0.25, 0.30),
    "cinder_lake_orta_alan": (0.35, 0.45, 0.30),
    "cinder_lake_taslik_guney_bati": (0.05, 0.68, 0.30),
}
INGENUITY_SAMPLES = (5, 20, 35, 50, 65, 80)
# Ingenuity seyir kamerası: 3,6 mrad/piksel açısal çözünürlük (WUSTL PDS Analyst's Notebook, M20 HELI);
# 6. uçuş 10 m irtifada (NASA). Görüntü merkezinde yaklaşık 0,036 m/piksel; balık gözü
# mercek nedeniyle kenarlara doğru piksel başına yer mesafesi artar.
INGENUITY_IFOV_RAD = 0.0036
INGENUITY_ALTITUDE_M = 10.0
INGENUITY_GSD_M = round(INGENUITY_IFOV_RAD * INGENUITY_ALTITUDE_M, 4)


def cruise_frame_count(manifest):
    """İlk iniş karesine kadar olan seyir karesi sayısı."""
    for index, frame in enumerate(manifest["frames"]):
        if not frame["imageid"].endswith("LUJ"):
            return index
    return len(manifest["frames"])


def trim_video(source, output, keep):
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    while len(frames) < keep:
        ok, image = capture.read()
        if not ok:
            break
        frames.append(image)
    capture.release()
    if len(frames) < keep:
        raise ValueError(f"Videoda {keep} kare bekleniyordu, {len(frames)} okundu.")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    for image in frames:
        writer.write(image)
    writer.release()
    return frames, fps


def cinder_samples(dem, folder, size_px=640):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    from prepare_cinder_lake_mission import hillshade

    written = []
    with rasterio.open(dem) as src:
        side = min(src.width, src.height)
        for name, (fx, fy, fs) in CINDER_CROPS.items():
            window = Window(int(fx * side), int(fy * side), int(fs * side), int(fs * side))
            z = src.read(1, window=window, out_shape=(size_px, size_px), resampling=Resampling.average,
                         masked=True).astype("float32").filled(np.nan)
            resolution = fs * side * abs(src.res[0]) / size_px
            rgb = np.ascontiguousarray(hillshade(z, resolution).transpose(1, 2, 0))
            path = folder / f"{name}.png"
            cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            written.append({"file": path.name, "source": "USGS Cinder Lake UAS DEM, doi:10.5066/P13W5FTZ (CC0)",
                            "ground_resolution_m": round(resolution, 3), "note": "Hillshade with Mars-like tint"})
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=ROOT / "data/videos/ingenuity_mars_navcam.avi")
    parser.add_argument("--dem", type=Path,
                        default=ROOT / "data/datasets/cinder_lake/cinder_lake_dem_2023_clip_454000_3907000_180m.tif")
    parser.add_argument("--output-video", type=Path, default=ROOT / "data/videos/ingenuity_mars_flight6.avi")
    parser.add_argument("--samples", type=Path, default=ROOT / "data/samples/mars")
    args = parser.parse_args()

    manifest = json.loads(args.video.with_suffix(".json").read_text(encoding="utf-8"))
    keep = cruise_frame_count(manifest)
    frames, fps = trim_video(args.video, args.output_video, keep)
    trimmed = dict(manifest, frames=manifest["frames"][:keep],
                   note=manifest.get("note", "") + f" Landing frames removed: kept the first {keep} cruise "
                        f"frames (image id ending LUJ) of {len(manifest['frames'])}.",
                   ground_resolution_m=INGENUITY_GSD_M,
                   ground_resolution_note="Approximate nadir GSD: 3.6 mrad/pixel IFOV x 10 m flight altitude; "
                                          "fisheye lens, larger toward the image edges.")
    args.output_video.with_suffix(".json").write_text(json.dumps(trimmed, indent=2), encoding="utf-8")

    args.samples.mkdir(parents=True, exist_ok=True)
    sources = []
    for index in INGENUITY_SAMPLES:
        path = args.samples / f"ingenuity_ucus6_kare{index:03d}.png"
        cv2.imwrite(str(path), frames[index])
        sources.append({"file": path.name, "source": manifest["frames"][index]["url"],
                        "note": "NASA/JPL-Caltech Ingenuity navigation camera, sol 91",
                        "ground_resolution_m": INGENUITY_GSD_M})
    if args.dem.is_file():
        sources += cinder_samples(args.dem, args.samples)
    else:
        print(f"DEM bulunamadı, Cinder Lake örnekleri atlandı: {args.dem}")
    (args.samples / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    print(f"Video: {keep}/{len(manifest['frames'])} kare, {keep / fps:.1f} s -> {args.output_video}")
    print(f"Örnekler: {len(sources)} görüntü -> {args.samples}")


if __name__ == "__main__":
    main()
