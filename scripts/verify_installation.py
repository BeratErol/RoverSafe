"""Yeni ortamda paket tutarlılığı, görüntü, video, metrik demo ve test sonuçlarını kaydeder."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def verify(output):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Yeni veya boş çıktı klasörü gerekli.')
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / 'temp'
    temporary.mkdir()
    env = dict(os.environ, TEMP=str(temporary), TMP=str(temporary), MPLBACKEND='Agg',
               PYTHONWARNINGS='ignore::PendingDeprecationWarning', PYTHONUTF8='1')
    rows = []
    tests_result = output / 'tests.json'
    # Test sonucu makine tarafından okunur; isteğe bağlı model testlerinin atlanması görünür kalır.
    test_code = '''import json,sys,unittest
suite=unittest.defaultTestLoader.discover('tests')
result=unittest.TextTestRunner(verbosity=1).run(suite)
with open(sys.argv[1],'w',encoding='utf-8') as stream:
 json.dump({'passed':result.wasSuccessful(),'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'skip_reasons':[reason for _,reason in result.skipped]},stream,indent=2)
sys.exit(0 if result.wasSuccessful() else 1)
'''
    commands = [
        ('dependencies', ['-m', 'pip', 'check']),
        ('image', ['main.py', 'data/samples/synthetic_terrain.png', '--score', '--output-dir', str(output / 'image')]),
        ('metric_demo', ['scripts/run_demo.py', '--rover-profile', 'configs/rover_husky_a200.json', '--output-dir', str(output / 'demo')]),
        ('video', ['scripts/benchmark_video.py', '--input', str(output / 'video_input.avi'), '--frames', '6',
                   '--repeats', '1', '--strides', '1', '2', '--output-dir', str(output / 'video')]),
        ('tests', ['-c', test_code, str(tests_result)]),
    ]
    # Sentetik video yalnız kurulum/codec kontrolüdür; gerçek video hızı ayrı ölçülür.
    import cv2
    image = cv2.imread(str(ROOT / 'data/samples/synthetic_terrain.png'))
    if image is None:
        raise FileNotFoundError('Dağıtılan örnek görüntü yok.')
    image = cv2.resize(image, (320, 240))
    writer = cv2.VideoWriter(str(output / 'video_input.avi'), cv2.VideoWriter_fourcc(*'MJPG'), 10, (320, 240))
    try:
        if not writer.isOpened():
            raise OSError('MJPG video yazıcısı açılamadı.')
        for _ in range(6):
            writer.write(image)
    finally:
        writer.release()
    for name, args in commands:
        tick = perf_counter()
        completed = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
        log = output / (name + '.log')
        log.write_text(completed.stdout + '\n' + completed.stderr, encoding='utf-8')
        rows.append({'check': name, 'passed': completed.returncode == 0, 'returncode': completed.returncode,
                     'seconds': perf_counter() - tick, 'log': log.name,
                     'log_sha256': hashlib.sha256(log.read_bytes()).hexdigest(), 'arguments': args})
        print(f'{name}: {"PASS" if completed.returncode == 0 else "FAIL"}', flush=True)
    inventory = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True, check=True)
    (output / 'installed.txt').write_text(inventory.stdout, encoding='utf-8')
    cfg = Path(sys.prefix) / 'pyvenv.cfg'
    isolated = (sys.prefix != sys.base_prefix and cfg.exists()
                and 'include-system-site-packages = false' in cfg.read_text().lower())
    release = ROOT / 'RELEASE_MANIFEST.json'
    source_integrity = None
    if release.exists():
        manifest = json.loads(release.read_text())
        source_integrity = all((ROOT / row['path']).is_file() and
                               hashlib.sha256((ROOT / row['path']).read_bytes()).hexdigest() == row['sha256']
                               for row in manifest['files'])
    result = {'completed': all(row['passed'] for row in rows) and isolated and source_integrity is not False,
              'isolated_environment': isolated, 'release_source_hashes_match': source_integrity,
              'python': platform.python_version(), 'executable': sys.executable, 'source_root': str(ROOT),
              'checks': rows, 'tests': json.loads(tests_result.read_text()) if tests_result.exists() else None,
              'scope': 'Installed dependency set only; optional dense/YOLO tests may be skipped. See tests and installed.txt.'}
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/install_verification'))
    args = parser.parse_args()
    result = verify(args.output_dir)
    print(args.output_dir / 'summary.json')
    raise SystemExit(0 if result['completed'] else 1)
