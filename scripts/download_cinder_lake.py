"""USGS Cinder Lake yükseklik modelinden projede kullanılan 180 × 180 m'lik kesiti indirir.

Kaynak dosya yaklaşık 4 GB'tır; tamamı indirilmez, yalnız gereken pencere HTTP aralık istekleriyle okunur.
Kaynak: USGS, doi:10.5066/P13W5FTZ (CC0). Piksel değerleri değiştirilmez.
"""

import argparse
from pathlib import Path

import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ("https://prod-is-usgs-sb-prod-publish.s3.amazonaws.com/69cebbc4b66b01fb592824b0/"
          "NASA_ARDVARC_Lake_Lunar_Analog_DEM_2023-003.tif")
WINDOW = (6853, 14906, 8491, 8491)  # sütun, satır, genişlik, yükseklik
OUTPUT = ROOT / "data/datasets/cinder_lake/cinder_lake_dem_2023_clip_454000_3907000_180m.tif"


def download(output, window=WINDOW):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Dosya zaten var: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    area = Window(*window)
    with rasterio.open("/vsicurl/" + SOURCE) as src:
        data = src.read(1, window=area)
        profile = {"driver": "GTiff", "height": area.height, "width": area.width, "count": 1, "dtype": data.dtype,
                   "crs": src.crs, "transform": src.window_transform(area), "nodata": src.nodata,
                   "compress": "deflate", "tiled": True}
    with rasterio.open(output, "w", **profile) as dst:
        dst.write(data, 1)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    print(download(parser.parse_args().output))
