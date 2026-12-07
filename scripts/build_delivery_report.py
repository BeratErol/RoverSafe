"""Son yazılım kontrollerini kaynak kayıtlarıyla birleştirir; saha kabulü iddia etmez."""

import argparse
from html import escape
import json
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from potsdam_data import sha256


def build(output, installation, tests):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Yeni veya boş çıktı klasörü gerekli.')
    paths = {'models': Path('outputs/aerial_completion/summary.json'),
             'distance': Path('outputs/distance_real/distance_summary.json'),
             'video': Path('outputs/video_delivery/summary.json'),
             'installation': Path(installation), 'tests': Path(tests)}
    records = {key: json.loads(path.read_text(encoding='utf-8')) for key, path in paths.items()}
    checks = {'model_quality': records['models']['checks_passed'],
              'mission_distance': records['distance']['checks_passed'],
              'video_processing': records['video']['completed'] and
                                  all(row['output_decode_passed'] for row in records['video']['results']),
              'isolated_installation': records['installation']['completed'] and
                                       records['installation']['release_source_hashes_match'] is True,
              'full_environment_tests': records['tests']['passed'] and records['tests']['skipped'] == 0}
    speed = []
    for profile in records['video']['profiles']:
        for stride in sorted({row['stride'] for row in records['video']['results']}):
            rows = [row for row in records['video']['results'] if row['profile'] == profile and row['stride'] == stride]
            speed.append({'profile': profile, 'stride': stride, 'repeats': len(rows),
                          'processing_fps_median': statistics.median(row['processing_fps'] for row in rows),
                          'end_to_end_fps_median': statistics.median(row['end_to_end_fps'] for row in rows)})
    result = {'software_checks_passed': all(checks.values()), 'checks': checks,
              'physical_field_test_performed': False, 'competition_certified': False,
              'sources': {key: {'path': str(path.resolve()), 'sha256': sha256(path)} for key, path in paths.items()},
              'tests': records['tests'], 'clean_install_tests': records['installation']['tests'],
              'video_medians': speed, 'distance_results': records['distance']['results'],
              'limitations': ['Physical rover and sensor validation remains unavailable.',
                              'Natural aerial test independence is by sequence, not verified geographic site.',
                              'Metric replay uses urban DSM; it is separate from the natural aerial RGB test.',
                              'Dense aerial video processing is not real time on the measured CPU.',
                              'Clean installation covers installed packages; optional model tests may be skipped.',
                              'Earlier short-route results remain valid historical records; distance study is a separate mission replay.']}
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    def link(path, title):
        relative = Path(os.path.relpath(Path(path).resolve(), output.resolve())).as_posix()
        return f'<a href="{escape(relative, quote=True)}">{escape(title)}</a>'
    links = [('outputs/aerial_completion/report.html', 'Model ve gerçek veri doğrulaması'),
             ('outputs/distance_real/report.html', 'Asgari mesafe deneyleri'),
             ('outputs/video_delivery/report.html', 'Video ölçümleri ve çıktı videoları'),
             (installation, 'Temiz kurulum kaydı'), (tests, 'Tam ortam test kaydı'),
             ('docs/SONUC_RAPORU.md', 'Sonuç raporu'), ('docs/SUNUM.md', 'Sunum metni')]
    if any(not Path(path).is_file() for path, _ in links):
        raise FileNotFoundError('Teslim raporu bağlantılarından biri bulunamadı.')
    page = '<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoverSafe teslim kontrolü</title>'
    page += '<style>body{font:17px system-ui;max-width:1100px;margin:30px auto;padding:16px;background:#101820;color:#eff5f7}a{color:#9de}td,th{padding:12px;text-align:left;border-bottom:1px solid #567}table{border-collapse:collapse}img{max-width:100%;height:auto}li{margin:10px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
    page += '<h1>RoverSafe teslim kontrolü</h1><p>Referans rover ve kayıtlı veri kapsamında yazılım doğrulaması. Fiziksel saha testi veya yarışma onayı değildir.</p>'
    page += '<table><tr><th>Kontrol</th><th>Sonuç</th></tr>' + ''.join(
        f'<tr><td>{escape(name)}</td><td>{"PASS" if passed else "FAIL"}</td></tr>' for name, passed in checks.items()) + '</table>'
    page += f'<p>Tam ortam: {records["tests"]["tests_run"]} test, {records["tests"]["skipped"]} atlanan. '
    page += f'Temiz kurulum: {records["installation"]["tests"]["tests_run"]} test, {records["installation"]["tests"]["skipped"]} atlanan isteğe bağlı test.</p>'
    page += '<h2>Gerçek görüntü ve DSM</h2><p>5 metre ayrım koşulunda 6,05 metre rota; 20 metre koşulunda öneri yok. Aynı kentsel örneğin görev tekrarıdır.</p>'
    image = Path(os.path.relpath(Path('outputs/distance_selected_latest/selection.png').resolve(), output.resolve())).as_posix()
    page += f'<img src="{escape(image, quote=True)}" alt="Seçilen rover ayak izi, çıkış ve 6,05 metre rota">'
    page += '<h2>Video hızı</h2><p>640×360, gerçek drone karelerinden yapay zamanlamalı 20 kare; üç tekrarın medyanı. CPU ölçümü; YOLO bu hız deneyine dahil değildir.</p>'
    page += '<table><tr><th>Profil</th><th>Kare adımı</th><th>İşleme FPS</th><th>Uçtan uca FPS</th></tr>'
    page += ''.join(f'<tr><td>{escape(row["profile"])}</td><td>{row["stride"]}</td><td>{row["processing_fps_median"]:.2f}</td><td>{row["end_to_end_fps_median"]:.2f}</td></tr>' for row in speed) + '</table>'
    page += '<h2>Kayıtlar</h2><ul>' + ''.join('<li>' + link(path, title) + '</li>' for path, title in links) + '</ul>'
    page += '<p>Açık sınırlar: ölçülmüş hareket limitleri, sensör hata kalibrasyonu ve gerçek rover deneyi yok. Doğal arazi RGB testi ile kentsel DSM görevi ayrı değerlendirmelerdir. Hava modeli mevcut CPU ölçümünde gerçek zamanlı değildir.</p>'
    page += '<p><a href="summary.json">Kaynak SHA-256 kayıtları ve kontrol özeti</a></p></html>'
    (output / 'report.html').write_text(page, encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/delivery'))
    parser.add_argument('--installation', type=Path, default=Path('outputs/install_delivery/summary.json'))
    parser.add_argument('--tests', type=Path, default=Path('outputs/final_tests.json'))
    args = parser.parse_args()
    result = build(args.output_dir, args.installation, args.tests)
    print(args.output_dir / 'report.html')
    raise SystemExit(0 if result['software_checks_passed'] else 1)
