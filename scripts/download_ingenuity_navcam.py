"""Ingenuity Mars helikopterinin aşağı bakan navigasyon kamerası (HELI_NAV) karelerinden video üretir.

Kaynak: NASA Mars 2020 ham görüntü yayını (kamu malı). Navigasyon kamerası 640x480 gri,
yere dik bakan bir kameradır; ERC/URC'deki drone keşif bakış açısına en yakın gerçek Mars verisidir.
Kareler zaman damgasına göre sıralanır; video FPS değeri gösterim içindir.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request

import cv2
import numpy as np

API = "https://mars.nasa.gov/rss/api/"


def fetch_json(params):
    url = API + "?" + urllib.parse.urlencode(params, safe=":")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "RoverSafe-research"}), timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def list_images(sol, page_size=100, max_pages=20):
    images = []
    for page in range(max_pages):
        data = fetch_json({"feed": "raw_images", "category": "ingenuity", "feedtype": "json", "ver": "1.2",
                           "num": page_size, "page": page, "order": "sol desc", "search": "|HELI_NAV",
                           "condition_2": f"{sol}:sol:gte", "condition_3": f"{sol}:sol:lte"})
        batch = data.get("images", [])
        images += [item for item in batch if item.get("camera", {}).get("instrument") == "HELI_NAV"]
        if len(batch) < page_size:
            break
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sol", type=int, default=91, help="Perseverance solü; 91 = Ingenuity 6. uçuş")
    parser.add_argument("--frames-dir", type=Path, default=Path("data/datasets/ingenuity_navcam"))
    parser.add_argument("--output", type=Path, default=Path("data/videos/ingenuity_mars_navcam.avi"))
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--max-images", type=int, default=200)
    args = parser.parse_args()
    images = list_images(args.sol)
    if len(images) < 3:
        parser.error(f"Sol {args.sol} için yeterli HELI_NAV görüntüsü bulunamadı ({len(images)}).")
    images.sort(key=lambda item: (item.get("date_taken_utc") or "", item["imageid"]))
    images = images[:args.max_images]
    frames_dir = args.frames_dir / f"sol_{args.sol:04d}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    records, writer, size = [], None, None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial.avi")
    try:
        for item in images:
            url = item["image_files"]["full_res"]
            target = frames_dir / Path(urllib.parse.urlsplit(url).path).name
            if not target.exists():
                request = urllib.request.Request(url, headers={"User-Agent": "RoverSafe-research"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    target.write_bytes(response.read())
                time.sleep(0.2)
            image = cv2.imread(str(target), cv2.IMREAD_UNCHANGED)
            if image is None:
                continue
            if image.dtype != np.uint8:
                image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if writer is None:
                size = (image.shape[1], image.shape[0])
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"MJPG"), args.fps, size)
                if not writer.isOpened():
                    raise OSError("Video yazıcısı açılamadı.")
            if (image.shape[1], image.shape[0]) != size:
                continue
            writer.write(image)
            records.append({"imageid": item["imageid"], "date_taken_utc": item.get("date_taken_utc"),
                            "url": url, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    finally:
        if writer is not None:
            writer.release()
    if len(records) < 3:
        raise SystemExit("Videoya yazılabilir yeterli kare yok.")
    temporary.replace(args.output)
    manifest = {"source": "NASA Mars 2020 raw images, Ingenuity HELI_NAV (public domain)", "sol": args.sol,
                "frames": records, "fps_display_only": args.fps, "size": list(size),
                "note": "Real Mars helicopter nadir navigation camera; grayscale; display FPS is not flight timing."}
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(records)} kare · {args.output}")


if __name__ == "__main__":
    main()
