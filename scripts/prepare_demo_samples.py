"""Arayüzün Dünya ve Potsdam örneklerini indirilen veri setlerinden hazırlar.

Hangi dosyanın hangi kaynaktan geldiği `data/samples/earth/sources.json` ve
`data/samples/potsdam/sources.json` içinde yazar. Görüntüler depoda ve teslim paketinde yoktur;
kendi kaynaklarından indirilir (bkz. README, "Veri seti"). Bulunamayan kaynak atlanır ve bildirilir.
"""

import argparse
import json
from pathlib import Path
import re

import cv2

ROOT = Path(__file__).resolve().parents[1]
CROP_PX = 640  # Potsdam kesiti: 0,05 m/piksel ölçekte 32 × 32 m.


def source_image(item, datasets):
    """sources.json kaydındaki görüntüyü veri setinden okur; kaynak dosya yoksa None döner."""
    text = item["source"]
    if "crop_xy" in item:
        tile = re.search(r"karo (\d+_\d+)", text).group(1)
        path = datasets / f"potsdam/top_potsdam_{tile}_RGB.tif"
        if not path.is_file():
            return None
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(path) as src:
            image = src.read([3, 2, 1], window=Window(*item["crop_xy"], CROP_PX, CROP_PX)).transpose(1, 2, 0)
        return image
    if text.startswith("AGT-CV"):
        frame = re.search(r"drone_frame_\d+", text).group(0)
        path = datasets / f"agt_cv_split/external_test/images/{frame}.png"
    else:
        dataset, name = text.split(", ")
        path = datasets / dataset / "images" / name
    image = cv2.imread(str(path)) if path.is_file() else None
    if image is not None and image.shape[1] > 960:
        image = cv2.resize(image, (960, round(image.shape[0] * 960 / image.shape[1])), interpolation=cv2.INTER_AREA)
    return image


def prepare(folder, datasets):
    written = 0
    for item in json.loads((folder / "sources.json").read_text(encoding="utf-8")):
        image = source_image(item, datasets)
        if image is None:
            print(f"Kaynak bulunamadı, atlandı: {item['file']} ({item['source']})")
            continue
        cv2.imwrite(str(folder / item["file"]), image)
        written += 1
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, default=ROOT / "data/datasets")
    args = parser.parse_args()
    for name in ("earth", "potsdam"):
        print(f"{name}: {prepare(ROOT / 'data/samples' / name, args.datasets)} örnek yazıldı")
