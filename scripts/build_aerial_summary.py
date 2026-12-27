"""Üç hava doğrulama işini kaynak kayıtlarıyla bir araya getirir; sınırlamaları korur."""

import argparse
from html import escape
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from roversafe.potsdam_data import sha256
from scripts.assess_readiness import model_check


def e2e_check(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    accepted=[]
    for row in data['results']:
        if row['method']!='improved_yolo' or not row['proposal']: continue
        metric=row['metrics']; route=row['route_metrics']
        clean=all(metric.get(key)==0 for key in ('footprint_non_target_fraction','footprint_unknown_fraction',
            'route_non_target_fraction','route_unknown_fraction')) and metric.get('route_envelope_outside_raster') is False
        accepted.append({'id':row['id'],'route_length_m':route.get('route_length_m'),
                         'semantic_envelope_clear':clean})
    return {'passed':bool(data['completed'] and any(r['semantic_envelope_clear'] and (r['route_length_m'] or 0)>0 for r in accepted)),
            'analysis_rows':len(data['results']),'accepted_automatic_yolo_cases':accepted,
            'rejected_rows':sum(not row['proposal'] for row in data['results']),
            'source_sha256':sha256(path)}


def build(output):
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError('Yeni veya boş çıktı klasörü gerekli.')
    urban=model_check('outputs/dense_aerial_full','aerial')
    natural=model_check('outputs/dense_aerial_joint','aerial')
    region=e2e_check('outputs/aerial_e2e_regions/summary.json')
    fixed=e2e_check('outputs/aerial_fixed/summary.json')
    comparison=json.loads(Path('outputs/aerial_urban_comparison/summary.json').read_text(encoding='utf-8'))
    result={'scope':'published rover reference and offline real-data software verification',
            'tasks':{'improved_aerial_model':urban,'independent_natural_aerial_test':natural,
                     'real_rgb_dsm_area_selection':region,'real_rgb_dsm_fixed_start':fixed},
            'checks_passed':all(v['passed'] for v in (urban,natural,region,fixed)),
            'same_tile_comparison':comparison['models'],
            'limitations':['No physical rover field test or organizer certification.',
                'Natural test independence is by recording sequence, not verified geographic site.',
                'Natural aerial subset has no aligned DSM; metric replay uses urban Potsdam data.',
                'Urban and joint model profiles have different scopes. The joint model abstained on the fixed urban exits in its replay.',
                'Accepted real-data routes are short (0.45 m and 1.00 m); no full race-course demonstration.',
                'Semantic labels and classifier scores do not measure ground bearing strength or physical safety.'],
            'physical_field_test_performed':False,'competition_certified':False}
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    links=[('Aynı hava verisinde model karşılaştırması','aerial_urban_comparison'),
           ('Bağımsız doğal arazi drone testi','aerial_natural_external'),
           ('Gerçek DSM ile alan seçimi','aerial_e2e_regions'),
           ('Gerçek DSM ile sabit başlangıç','aerial_fixed'),
           ('Birleşik modelin kentsel görev retleri','aerial_e2e_joint')]
    page='<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoverSafe hava doğrulaması</title>'
    page+='<style>body{font:17px system-ui;background:#101820;color:#eef3f5;max-width:1100px;margin:30px auto;padding:18px}a{color:#9de}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#20303b;padding:18px}li{margin:12px 0}</style>'
    page+='<h1>Hava modeli ve gerçek veri doğrulaması</h1><p>Yayımlanmış Husky referansı ve kayıtlı veriyle yazılım değerlendirmesi. Fiziksel saha testi değildir.</p><ul>'
    page+=''.join(f'<li><a href="../{folder}/report.html">{escape(title)}</a></li>' for title,folder in links)+'</ul>'
    page+='<p>Kentsel test precision %89,76 / recall %54,58. Ayrı doğal arazi test sekansı precision %87,86 / recall %53,65.</p>'
    page+='<p>Metre tabanlı örneklerde kentsel profil kullanılır. Birleşik modelin kentsel görevlerdeki önerisiz sonuçları ayrıca korunur. Kısa rota örnekleri uzun parkur doğrulaması değildir.</p>'
    page+='<pre>'+escape(json.dumps(result,indent=2,ensure_ascii=False))+'</pre></html>'
    (output/'report.html').write_text(page,encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/aerial_completion'))
    args=parser.parse_args()
    result=build(args.output_dir)
    print(args.output_dir/'report.html')
    raise SystemExit(0 if result['checks_passed'] else 1)
