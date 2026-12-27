"""Cinder Lake krater alanı (gezegen yüzeyi analog sahası) İHA DEM'inden metre tabanlı görev hazırlar.

Kaynak: USGS, "Cinder Lake Crater Field Uncrewed Aerial System-Derived Digital Elevation Models"
(doi:10.5066/P13W5FTZ, CC0). Yaklaşık 2 cm çözünürlüklü, kraterli ve engebeli bir analog arazi.
Veri setinde ortofoto olmadığından görüntü katmanı DEM'den gölgelendirme ile üretilir; karar yalnız
yükseklik geometrisine (eğim, pürüzlülük, basamak, açıklık) dayanır. Başlangıç bölgesi ve çıkış,
planlayıcı çalışmadan önce sahne geometrisinden bağımsız olarak sabit kurallarla tanımlanır.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import from_bounds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from roversafe.rover_profile import RoverProfile  # noqa: E402


def hillshade(z, resolution, azimuth=315.0, altitude=45.0):
    filled = np.where(np.isfinite(z), z, np.nanmean(z))
    dy, dx = np.gradient(filled, resolution)
    slope = np.pi / 2 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az, alt = np.deg2rad(azimuth), np.deg2rad(altitude)
    shade = np.sin(alt) * np.sin(slope) + np.cos(alt) * np.cos(slope) * np.cos(az - aspect)
    shade = np.clip(shade, 0, 1)
    # Mars benzeri kızıl ton yalnız görselleştirme içindir.
    rgb = np.stack([shade * 205 + 35, shade * 120 + 25, shade * 80 + 15]).astype("uint8")
    rgb[:, ~np.isfinite(z)] = 0
    return rgb


def prepare(dem_path, output, *, center=None, size_m=40.0, resolution_m=0.05, rover_profile=None,
            zone_fraction=0.3):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Yeni veya boş bir çıktı klasörü seçin.")
    profile_data = json.loads(Path(rover_profile).read_text(encoding="utf-8")) if rover_profile else None
    profile = RoverProfile(**profile_data["profile"]) if profile_data else RoverProfile()
    with rasterio.open(dem_path) as src:
        if src.crs is None or not src.crs.is_projected:
            raise ValueError("DEM metre tabanlı projeksiyonlu bir CRS içermeli.")
        if center is None:
            center = ((src.bounds.left + src.bounds.right) / 2, (src.bounds.bottom + src.bounds.top) / 2)
        half = size_m / 2
        left, bottom, right, top = center[0] - half, center[1] - half, center[0] + half, center[1] + half
        window = from_bounds(left, bottom, right, top, src.transform)
        shape = (int(round(size_m / resolution_m)),) * 2
        z = src.read(1, window=window, out_shape=shape, resampling=Resampling.average, masked=True,
                     boundless=True).astype("float32").filled(np.nan)
        crs = src.crs
    valid = np.isfinite(z)
    if valid.mean() < 0.9:
        raise ValueError(f"Seçilen pencerenin yalnız %{100 * valid.mean():.0f} kadarı geçerli; merkezi değiştirin.")
    output.mkdir(parents=True, exist_ok=True)
    transform = from_origin(left, top, resolution_m, resolution_m)
    rows, cols = shape
    ground = valid.astype("uint8")  # Yüzey sınıfı yok: her geçerli hücre aday; karar geometriye dayanır.
    allowed = ground.copy()
    zone = np.zeros(shape, dtype="uint8")
    width = int(cols * zone_fraction)
    zone[int(rows * 0.15):int(rows * 0.85), int(cols * 0.08):int(cols * 0.08) + width] = 1
    mission = {"mode": "select_within_zone", "exit_pixel": [int(cols * 0.85), rows // 2],
               "rule_context": "Analog-site research mission: start zone on the west side, exit on the east side; "
                               "defined by fixed fractions before planning; no competition rule claim."}
    spec = {"ground_mode": "reference", "elevation_unit": "m", "elevation_kind": "DSM",
            "ground_mask_source": "All valid DEM cells; no semantic surface labels. Decision uses elevation geometry only.",
            "dataset_source": "USGS Cinder Lake Crater Field UAS-derived DEM, doi:10.5066/P13W5FTZ (CC0); "
                              f"window center {center[0]:.2f},{center[1]:.2f}, {size_m} m, resampled to {resolution_m} m.",
            "mission_source": mission["rule_context"], "rover": asdict(profile), "mission": mission}
    if profile_data:
        spec["rover_profile_provenance"] = profile_data["provenance"]
    layers = (("rgb", hillshade(z, resolution_m)), ("elevation", z[None]), ("ground_mask", ground[None]),
              ("allowed_mask", allowed[None]), ("start_zone", zone[None]))
    for key, array in layers:
        spec[key] = key + ".tif"
        with rasterio.open(output / spec[key], "w", driver="GTiff", height=rows, width=cols, count=len(array),
                           dtype=array.dtype, crs=crs, transform=transform, compress="deflate",
                           nodata=np.nan if array.dtype == np.float32 else None) as dst:
            dst.write(array)
    path = output / "manifest.json"
    path.write_text(json.dumps(spec, indent=2, allow_nan=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cinder_lake_inputs"))
    parser.add_argument("--center", type=float, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--size-m", type=float, default=40.0)
    parser.add_argument("--resolution-m", type=float, default=0.05)
    parser.add_argument("--rover-profile", type=Path, default=ROOT / "configs/rover_husky_a200.json")
    args = parser.parse_args()
    print(prepare(args.dem, args.output_dir, center=args.center, size_m=args.size_m,
                  resolution_m=args.resolution_m, rover_profile=args.rover_profile))
