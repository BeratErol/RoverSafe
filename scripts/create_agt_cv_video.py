"""AGT-CV ayrı test kaydından ardışık tepeden drone karelerini indirip demo videosu üretir.

Yalnız seçilen kareler HTTP Range ile resmî arşivden açılır. Kareler eğitim/doğrulamada
kullanılmayan dış test sekansındandır (20260318_140904). Video FPS değeri gösterim içindir;
gerçek uçuş zamanlaması iddia edilmez.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from download_agt_cv import extract_member  # noqa: E402


def frame_number(name):
    return int(Path(name).stem.rsplit('_', 1)[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=ROOT / 'data/datasets/agt_cv/archive_index.json')
    parser.add_argument('--start', type=int, default=400)
    parser.add_argument('--end', type=int, default=480)
    parser.add_argument('--step', type=int, default=2)
    parser.add_argument('--frames-dir', type=Path, default=ROOT / 'data/datasets/agt_cv_video/frames')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/videos/agt_cv_natural_demo.avi')
    parser.add_argument('--max-side', type=int, default=960)
    parser.add_argument('--fps', type=float, default=5.0)
    args = parser.parse_args()
    if args.step < 1 or args.end <= args.start:
        parser.error('Geçerli bir kare aralığı ve pozitif adım verin.')
    index = json.loads(args.index.read_text(encoding='utf-8'))
    entries = sorted((entry for entry in index['entries']
                      if entry['name'].startswith('drone_frames/drone_frame_') and entry['name'].endswith('.jpg')
                      and args.start <= frame_number(entry['name']) <= args.end),
                     key=lambda entry: frame_number(entry['name']))
    entries = [entry for entry in entries if (frame_number(entry['name']) - args.start) % args.step == 0]
    if len(entries) < 3:
        parser.error('Aralıkta yeterli kare yok.')
    args.frames_dir.mkdir(parents=True, exist_ok=True)
    records, writer, size = [], None, None
    temporary = args.output.with_suffix('.partial.avi')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for entry in entries:
            target = args.frames_dir / Path(entry['name']).name
            if not target.exists():
                extract_member(index, entry, target)
            image = cv2.imread(str(target))
            if image is None:
                raise ValueError(f'Kare okunamadı: {target}')
            scale = min(1.0, args.max_side / max(image.shape[:2]))
            if scale < 1.0:
                image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if writer is None:
                size = (image.shape[1], image.shape[0])
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'MJPG'), args.fps, size)
                if not writer.isOpened():
                    raise OSError('Video yazıcısı açılamadı.')
            if (image.shape[1], image.shape[0]) != size:
                raise ValueError('Kare boyutları farklı.')
            writer.write(image)
            records.append({'member': entry['name'], 'frame': frame_number(entry['name']),
                            'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
    finally:
        if writer is not None:
            writer.release()
    temporary.replace(args.output)
    manifest = {'source': index['url'], 'sequence': '20260318_140904', 'split': 'external_test',
                'frames': records, 'video': str(args.output), 'fps_display_only': args.fps,
                'size': list(size), 'note': 'Held-out natural drone sequence; display FPS is not flight timing.'}
    args.output.with_suffix('.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'{len(records)} kare · {args.output}')


if __name__ == '__main__':
    main()
