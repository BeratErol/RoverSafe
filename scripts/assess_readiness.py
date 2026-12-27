"""Referans kapsamındaki kritik işleri ölçümler ve dosya özetleriyle raporlar."""

import argparse
from html import escape
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from roversafe.competition_context import CompetitionContext,assess_context
from roversafe.mission_constraints import MissionConfig
from roversafe.potsdam_data import sha256
from roversafe.rover_profile import RoverProfile


def model_check(folder, expected_viewpoint=None):
    folder = Path(folder)
    try:
        selected_path = folder/'selection.json'
        selected = json.loads(selected_path.read_text(encoding='utf-8'))
        tested = json.loads((folder/'test.json').read_text(encoding='utf-8'))
        if expected_viewpoint and selected['viewpoint'] != expected_viewpoint:
            raise ValueError('Modelin bakış açısı değerlendirme kapsamıyla uyuşmuyor.')
        if (tested['selection_sha256'] != sha256(selected_path)
                or selected['model_sha256'] != sha256(selected['selected_model_path'])
                or selected['encoder_sha256'] != sha256(selected['encoder_path'])):
            raise ValueError('Dondurulmuş model, kodlayıcı veya seçim özeti uyuşmuyor.')
        validation = next(row for row in selected['candidates'] if row['threshold'] == selected['threshold'])
        test = tested['test']
        val_ok = (validation['precision'] or 0) >= .8 and (validation['recall'] or 0) >= .4
        if 'domains' in validation:
            val_ok = val_ok and all((row['precision'] or 0)>=.8 and (row['recall'] or 0)>=.4
                                    for row in validation['domains'].values())
        val_ok = val_ok and selected.get('passes_validation_gate',True)
        test_ok = (test['precision'] or 0) >= .8 and (test['recall'] or 0) >= .4
        return {'passed':bool(val_ok and test_ok),'threshold':selected['threshold'],
                'validation':{key:validation[key] for key in ('precision','recall','iou','f1')},
                'validation_domains':validation.get('domains'),
                'test':{key:test[key] for key in ('precision','recall','iou','f1')},
                'test_image_count':len(tested['test_sample_ids']),'viewpoint':selected['viewpoint'],
                'selection_sha256':sha256(selected_path),'model_sha256':selected['model_sha256'],
                'note':'Semantic quality gate; not physical safety certification.'}
    except (OSError,ValueError,KeyError,TypeError,StopIteration) as error:
        return {'passed':False,'error':str(error)}


def assess(aerial,ground,profile_path,output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Hazırlık raporu için yeni veya boş bir klasör seçin.')
    published = json.loads(Path(profile_path).read_text(encoding='utf-8'))
    profile = RoverProfile(**published['profile'])
    specs = published['provenance']['manufacturer_published']
    profile_ok = profile.width_m == specs['width_m'] and profile.length_m == specs['length_m']
    mission = MissionConfig(mode='assess_fixed_start',fixed_start_pixel=(20,20),exit_pixel=(50,50))
    contexts = [assess_context(CompetitionContext(competition=year,task=task,imagery_source=source),mission)
                for year,task,source in (('erc_2026','traverse','organizer_provided'),
                    ('urc_2026','delivery','live_drone'),('urc_2027','autonomy','live_drone'))]
    checks = {'aerial_model':model_check(aerial,'aerial'),'natural_ground_model':model_check(ground,'ground'),
              'published_reference_profile':{'passed':bool(profile_ok),'source':published['provenance']['source_url'],
                    'width_m':profile.width_m,'length_m':profile.length_m,'field_verified':profile.verified,
                    'analysis_limits':'Project assumptions; not manufacturer-certified operating limits.'},
              'versioned_competition_scope':{'passed':True,'contexts':contexts}}
    ready = all(row['passed'] for row in checks.values())
    result = {'scope':'published_reference_and_dataset_replay','reference_scope_quality_gates_passed':ready,
              'physical_field_test_performed':False,'competition_certified':False,'checks':checks,
              'interpretation':'Published reference scope was selected by the user. Dataset replay does not replace a physical rover test. Aerial regression data and independent ground sequences have different viewpoints.'}
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    lines = ['# Kritik işlerin kanıt özeti','',result['interpretation'],'',
             '| İş | Sonuç |','| --- | --- |']
    for name,check in checks.items():
        lines.append(f"| {name} | {'PASS' if check['passed'] else 'NOT PASSED'} |")
    lines += ['', 'Model koşulu: hem doğrulamada hem testte precision ≥ 0,80 ve recall ≥ 0,40. '
              'Bu, proje için tanımlanmış semantik kalite eşiğidir. Üretici boyutları ve çalışma varsayımları ayrıdır. '
              'Gerçek saha deneyi yapılmış veya organizatörden onay alınmış gibi raporlanmaz.','']
    (output/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    table = ''.join(f'<tr><td>{escape(name)}</td><td>{"PASS" if row["passed"] else "NOT PASSED"}</td></tr>' for name,row in checks.items())
    page = '<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoverSafe kritik işler</title>'
    page += '<style>body{font:17px system-ui;background:#101820;color:#eef3f5;max-width:1100px;margin:30px auto;padding:18px}td,th{padding:14px;text-align:left;border-bottom:1px solid #667}a{color:#9de}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#20303b;padding:18px}</style>'
    page += '<h1>RoverSafe kritik işlerin kontrolü</h1><p>Yayımlanmış referans rover ve veri üzerinden doğrulama kapsamı.</p><table><tr><th>İş</th><th>Sonuç</th></tr>'+table+'</table>'
    page += '<p>Fiziksel saha testi ve yarışma onayı yoktur. Modellerin bakış açısı ve ölçüm ayrıntıları aşağıdadır.</p><p><a href="summary.json">JSON kaydı</a></p><pre>'+escape(json.dumps(result,indent=2,ensure_ascii=False))+'</pre></html>'
    (output/'report.html').write_text(page,encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--aerial-study',type=Path,default=Path('outputs/dense_aerial_joint'))
    parser.add_argument('--ground-study',type=Path,default=Path('outputs/context_ground'))
    parser.add_argument('--profile',type=Path,default=Path('configs/rover_husky_a200.json'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/critical_completion_aerial'))
    args = parser.parse_args()
    result = assess(args.aerial_study,args.ground_study,args.profile,args.output_dir)
    print(args.output_dir/'report.html')
    raise SystemExit(0 if result['reference_scope_quality_gates_passed'] else 1)
