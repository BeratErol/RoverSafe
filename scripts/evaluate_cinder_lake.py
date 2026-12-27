"""Görüntüden yapılan başlangıç alanı önerisini Cinder Lake yükseklik verisiyle doğrular.

Soru: Sistem yalnız kuşbakışı görüntüye bakarak bir alan önerdiğinde, o alan gerçekten
düz ve engelsiz mi? Cevap için aynı sahanın 2 cm'lik İHA yükseklik modeli (DEM) kullanılır.

Yöntem:
1. 180 m'lik DEM kesiti 5 × 5 (hafif örtüşen) pencereye bölünür; her pencere 0,075 m/piksel.
2. Her pencereden yalnız görüntü üretilir (Mars tonlu gölgelendirme). İşlem hattı bu görüntüyü
   ölçekli ayarlarla (Husky A200 + 0,20 m güvenlik payı + 1 m bırakma payı) analiz eder;
   yükseklik değerlerini görmez.
3. Doğruluk verisi DEM'den çıkarılır: bir hücre eğim ≤ 10°, pürüzlülük ≤ 0,02 m ve basamak
   ≤ 0,05 m ise güvenlidir (configs/rover_husky_a200.json proje sınırları).
4. Önerilen rover ayak izi + 0,20 m pay tamamen güvenli hücrelerden oluşuyorsa öneri "güvenli"dir.
   Bırakma payı alanının güvenli hücre oranı ayrıca ölçülür.
5. Karşılaştırma: aynı penceredeki bütün olası konumlar içinden rastgele seçilen bir noktanın
   güvenli olma olasılığı (taban oran) tam olarak hesaplanır.

Sınırlama: görüntü DEM'den üretildiği için kayalar ve kenarlar gerçek fotoğraftan daha net görünür;
sonuç, gerçek kamera görüntüsünde beklenen başarının üst sınırına yakındır. Hafif eğimler
gölgelendirmede zayıf göründüğünden eğim hataları bu testte ortaya çıkar.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from roversafe.elevation_analysis import analyze_elevation  # noqa: E402
from roversafe.ground_scale import GroundScale  # noqa: E402
from roversafe.pipeline import process_frame  # noqa: E402
from roversafe.risk_overlay import render_risk, top_candidates  # noqa: E402

DEFAULT_DEM = ROOT / "data/datasets/cinder_lake/cinder_lake_dem_2023_clip_454000_3907000_180m.tif"

# Arayüzdeki "Doğruluk kontrolü" bölümünde yan yana gösterilen üç parça.
EXAMPLE_TILES = {"r1c1": 1, "r2c2": 2, "r1c0": 3}


def safe_cells(z, resolution, profile):
    elevation = analyze_elevation(z, resolution, resolution, window_size=5)
    slope, roughness, step = elevation.decision_maps()
    return (elevation.valid & (slope <= profile["max_slope_deg"]) & (roughness <= profile["max_roughness_m"])
            & (step <= profile["max_step_m"]))


def box_fraction(integral, box):
    x, y, w, h = box
    rows, cols = integral.shape[0] - 1, integral.shape[1] - 1
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, cols), min(y + h, rows)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    total = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
    return float(total) / (w * h)  # Görüntü dışı kısım güvensiz sayılır.


def base_rate(safe, width, height):
    """Bütün tam sığan konumlar içinde ayak izinin tamamen güvenli olma oranı."""
    integral = cv2.integral(safe.astype(np.uint8), sdepth=cv2.CV_64F)
    sums = (integral[height:, width:] - integral[:-height, width:]
            - integral[height:, :-width] + integral[:-height, :-width])
    return float((sums == width * height).mean()) if sums.size else 0.0


def evaluate(dem, output, *, grid=5, tile_px=512, resolution=0.075, drop_error_m=1.0):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from prepare_cinder_lake_mission import hillshade

    profile = json.loads((ROOT / "configs/rover_husky_a200.json").read_text(encoding="utf-8"))["profile"]
    scale = GroundScale(resolution, rover_length_m=profile["length_m"], rover_width_m=profile["width_m"],
                        safety_margin_m=profile["margin_m"], drop_error_m=drop_error_m)
    options = scale.frame_options()
    rover_w, rover_h = scale.pixels(profile["length_m"]), scale.pixels(profile["width_m"])
    safety = scale.pixels(profile["margin_m"])
    check_w, check_h = rover_w + 2 * safety, rover_h + 2 * safety
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], []
    with rasterio.open(dem) as src:
        left, bottom, right, top = src.bounds
        size_m = tile_px * resolution
        stride_x = (right - left - size_m) / (grid - 1)
        stride_y = (top - bottom - size_m) / (grid - 1)
        for gy in range(grid):
            for gx in range(grid):
                x0, y1 = left + gx * stride_x, top - gy * stride_y
                window = from_bounds(x0, y1 - size_m, x0 + size_m, y1, src.transform)
                z = src.read(1, window=window, out_shape=(tile_px, tile_px), resampling=Resampling.average,
                             masked=True, boundless=True).astype("float32").filled(np.nan)
                if np.isfinite(z).mean() < 0.95:
                    continue
                image = cv2.cvtColor(np.ascontiguousarray(hillshade(z, resolution).transpose(1, 2, 0)),
                                     cv2.COLOR_RGB2BGR)
                frame = process_frame(image, **options)
                safe = safe_cells(z, resolution, profile)
                integral = cv2.integral(safe.astype(np.uint8), sdepth=cv2.CV_64F)
                picks = top_candidates(frame, 3)
                checks = []
                for pick in picks:
                    cx, cy = pick["center"]
                    footprint_ok = box_fraction(integral, (cx - check_w // 2, cy - check_h // 2, check_w, check_h)) == 1.0
                    checks.append({"center_px": [cx, cy], "score": round(pick["score"], 4), "safe": footprint_ok,
                                   "drop_zone_safe_fraction": round(box_fraction(integral, pick["margin_box"]), 4)})
                row = {"tile": f"r{gy}c{gx}", "status": frame.scoring.status,
                       "safe_cell_fraction": round(float(safe.mean()), 4),
                       "random_safe_rate": round(base_rate(safe, check_w, check_h), 4),
                       "best": checks[0] if checks else None, "top3": checks}
                rows.append(row)
                overlay = render_risk(frame)
                truth = overlay.copy()
                truth[~safe] = (0.5 * truth[~safe] + 0.5 * np.array([255, 255, 255])).astype(np.uint8)
                if row["tile"] in EXAMPLE_TILES:
                    number = EXAMPLE_TILES[row["tile"]]
                    cv2.imwrite(str(output / f"example_{number}_decision.png"), overlay)
                    cv2.imwrite(str(output / f"example_{number}_check.png"), truth)
                tiles.append(cv2.resize(np.hstack([overlay, truth]), (512, 256)))
    selected = [row for row in rows if row["best"] is not None]
    top3 = [check for row in selected for check in row["top3"]]
    summary = {
        "dem": Path(dem).name, "tiles": len(rows), "resolution_m": resolution, "tile_size_m": tile_px * resolution,
        "rover_profile": profile["name"], "safety_margin_m": profile["margin_m"], "drop_error_m": drop_error_m,
        "safe_cell_rule": {k: profile[k] for k in ("max_slope_deg", "max_roughness_m", "max_step_m")},
        "selected_tiles": len(selected),
        "best_safe_rate": round(sum(r["best"]["safe"] for r in selected) / len(selected), 4) if selected else None,
        "top3_safe_rate": round(sum(c["safe"] for c in top3) / len(top3), 4) if top3 else None,
        "best_drop_zone_safe_fraction_mean": round(float(np.mean([r["best"]["drop_zone_safe_fraction"] for r in selected])), 4)
        if selected else None,
        "random_safe_rate_mean": round(float(np.mean([r["random_safe_rate"] for r in rows])), 4) if rows else None,
        "interpretation": "Image-only recommendation checked against DEM-derived safe cells. The image is a hillshade "
                          "rendered from the same DEM, so it is an upper-bound test for real camera imagery.",
        "rows": rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if tiles:
        columns = 5
        while len(tiles) % columns:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
        cv2.imwrite(str(output / "tiles.png"), sheet)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dem", type=Path, default=DEFAULT_DEM)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/cinder_lake_validation")
    parser.add_argument("--drop-error-m", type=float, default=1.0)
    args = parser.parse_args()
    summary = evaluate(args.dem, args.output_dir, drop_error_m=args.drop_error_m)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
