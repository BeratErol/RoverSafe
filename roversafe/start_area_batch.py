"""Manifest listesini işler; yöntemleri aynı görevde, etiketleri sonradan okuyarak karşılaştırır."""

import argparse
import csv
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from roversafe.mission_constraints import MissionConfig
from roversafe.rover_profile import RoverProfile
from dataclasses import asdict
from roversafe.start_area_cli import run
from roversafe.start_area_evaluation import aggregate, evaluate, read_reference
from roversafe.start_area_export import fingerprint_inputs
from roversafe.batch_report import write_html


def mission_identity(path, spec):
    """Algılama yöntemi değişirken arazi, rover ve görev sabit kalmalıdır."""
    base = path.parent
    identity = {key: str((base/spec[key]).resolve()) for key in ('rgb','elevation','allowed_mask','start_zone')}
    identity.update(rover=asdict(RoverProfile(**spec.get('rover',{}))),
                    mission=asdict(MissionConfig(**spec['mission'])), window_size=spec.get('window_size',5),
                    elevation_unit=spec.get('elevation_unit'), elevation_kind=spec.get('elevation_kind'))
    quality = dict(spec.get('elevation_quality',{}))
    for key in ('validity_mask','error_bound_raster'):
        if quality.get(key) is not None:
            quality[key] = str((base/quality[key]).resolve())
    identity['elevation_quality'] = quality
    identity['competition_context'] = spec.get('competition_context',{})
    return json.dumps(identity,sort_keys=True)


def load_protocol(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(spec,dict) or not isinstance(spec.get('cases'),list) or not spec['cases']:
        raise ValueError('Toplu protokol boş olmayan cases listesi içermeli.')
    ids, methods, identities, references = set(), set(), {}, {}
    cases = []
    for item in spec['cases']:
        if not isinstance(item,dict):
            raise ValueError('Her görev bir JSON nesnesi olmalı.')
        for key in ('id','mission_id','method'):
            if not isinstance(item.get(key),str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',item[key]):
                raise ValueError(f'{key} yalnız harf, sayı, alt çizgi ve kısa çizgi içermeli.')
        pair = (item['mission_id'],item['method'])
        if item['id'] in ids or pair in methods:
            raise ValueError('Görev kimliği ve görev/yöntem çifti tekrar edemez.')
        ids.add(item['id']); methods.add(pair)
        if not isinstance(item.get('manifest'),str) or not item['manifest'].strip():
            raise ValueError('Her görev manifest dosyasını belirtmeli.')
        case = dict(item, manifest=str((path.parent/item['manifest']).resolve()))
        if item.get('reference_mask') is not None:
            if not isinstance(item['reference_mask'],str) or not item['reference_mask'].strip():
                raise ValueError('reference_mask bir dosya yolu olmalı.')
            case['reference_mask'] = str((path.parent/item['reference_mask']).resolve())
        reference = case.get('reference_mask')
        if item['mission_id'] in references and references[item['mission_id']] != reference:
            raise ValueError('Aynı görevde yöntemler aynı değerlendirme maskesini kullanmalı.')
        references[item['mission_id']] = reference
        # Eksik/bozuk manifest, çalışma sırasında başarısız satır olarak kaydedilir.
        try:
            manifest = Path(case['manifest'])
            raw = json.loads(manifest.read_text(encoding='utf-8-sig'))
            identity = mission_identity(manifest,raw)
        except (OSError,ValueError,KeyError,TypeError):
            identity = None
        if identity is not None:
            if item['method'] == 'reference' and raw.get('ground_mode','reference') != 'reference':
                raise ValueError('reference yöntemi referans zemin modunu kullanmalı.')
            previous = identities.setdefault(item['mission_id'],identity)
            if previous != identity:
                raise ValueError('Aynı mission_id için arazi, rover, görev ve yükseklik ayarları eşleşmeli.')
        cases.append(case)
    return spec, cases


def paired_comparison(rows):
    groups = {}
    pairs = []
    for row in rows:
        groups.setdefault(row['mission_id'],{})[row['method']] = row
    for mission, methods in groups.items():
        baseline = methods.get('reference')
        if baseline is None or baseline['status'] == 'analysis_failed':
            continue
        for method,row in methods.items():
            if method == 'reference' or row['status'] == 'analysis_failed':
                continue
            pairs.append({'mission_id':mission,'method':method,
                          'reference_proposal':baseline['proposal'],'method_proposal':row['proposal'],
                          'missed_reference_proposal':baseline['proposal'] and not row['proposal'],
                          'proposal_without_reference':row['proposal'] and not baseline['proposal'],
                          'both_abstained':not row['proposal'] and not baseline['proposal']})
    return pairs


def run_batch(protocol_path, output_dir):
    protocol_path, output = Path(protocol_path).resolve(), Path(output_dir).resolve()
    spec, cases = load_protocol(protocol_path)
    for case in cases:
        for key in ('manifest','reference_mask'):
            if case.get(key) and Path(case[key]).is_relative_to(output):
                raise ValueError('Manifest ve değerlendirme maskesi toplu çıktı klasörünün dışında olmalı.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Toplu çalışma için yeni veya boş bir çıktı klasörü seçin.')
    output.mkdir(parents=True,exist_ok=True)
    protocol_fingerprint = fingerprint_inputs({protocol_path},protocol_path)[0]
    rows = []
    for case in cases:
        tick = perf_counter()
        folder = output/case['id']
        row = {key:case[key] for key in ('id','mission_id','method','manifest')}
        row.update(status='analysis_failed',proposal=False,metrics=None,error=None,evaluation_error=None,
                   output_directory=case['id'])
        try:
            report = run(case['manifest'],folder)
            row.update(status=report['status'],proposal=report['best'] is not None,
                       ground_mode=report['perception']['ground_mode'],counts=report['counts'])
            row['routing'] = report['routing']
            row['point_checks'] = report['point_checks']
            row['route_metrics'] = ({key:report['best'][key] for key in
                ('route_length_m','route_cost_m_equivalent','route_max_terrain_risk','route_min_clearance_m')}
                if report['best'] is not None else {})
        except Exception as error:
            row['error'] = str(error)
        else:
            if case.get('reference_mask'):
                try:
                    # Değerlendirme dosyası hiçbir algılama çağrısına verilmez.
                    reference, known = read_reference(case['reference_mask'],report)
                    with np.load(folder/'perception.npz') as maps:
                        effective_ground = maps['ground'] & ~maps['obstacles']
                        row['metrics'] = evaluate(report,effective_ground,reference,known)
                    row['reference_fingerprint'] = fingerprint_inputs({Path(case['reference_mask'])},protocol_path)[0]
                except Exception as error:
                    row['metrics'] = None
                    row['evaluation_error'] = str(error)
        row['seconds'] = perf_counter()-tick
        rows.append(row)
        print(f"{case['id']}: {row['status']}",flush=True)
    methods = {method:aggregate([row for row in rows if row['method'] == method])
               for method in sorted({row['method'] for row in rows})}
    pairs = paired_comparison(rows)
    paired_methods = {}
    for method in sorted({pair['method'] for pair in pairs}):
        items = [pair for pair in pairs if pair['method'] == method]
        paired_methods[method] = {'completed_pair_count':len(items),
                                  **{key:sum(pair[key] for pair in items) for key in
                                     ('missed_reference_proposal','proposal_without_reference','both_abstained')}}
    summary = {'kind':'start_area_batch_v1', 'completed':all(row['error'] is None and row['evaluation_error'] is None for row in rows),
               'protocol':spec, 'protocol_fingerprint':protocol_fingerprint, 'methods':methods,
               'pairs':pairs, 'paired_methods':paired_methods, 'results':rows,
               'interpretation':'Semantic proxy evaluation, not physical safety. Reference-assisted runs are not automatic perception results. Abstention is not automatically success.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    flat = [{**{key:row.get(key) for key in ('id','mission_id','method','status','proposal','seconds','error','evaluation_error')},
             **{key:(row.get('route_metrics') or {}).get(key) for key in
                ('route_length_m','route_cost_m_equivalent','route_max_terrain_risk','route_min_clearance_m')},
             **{key:(row.get('metrics') or {}).get(key) for key in ('precision','recall','iou','footprint_non_target_fraction',
                'footprint_unknown_fraction','route_non_target_fraction','route_unknown_fraction')}} for row in rows]
    with (output/'summary.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines = ['# Başlangıç alanı karşılaştırması', '', summary['interpretation'], '',
             '| Görev | Yöntem | Durum | IoU | Ayak izi hedef dışı | Rota hedef dışı |',
             '| --- | --- | --- | --- | --- | --- |']
    def display(value):
        return '—' if value is None else f'{value:.4f}'
    for row in flat:
        lines.append(f"| {row['mission_id']} | {row['method']} | {row['status']} | {display(row['iou'])} | "
                     f"{display(row['footprint_non_target_fraction'])} | {display(row['route_non_target_fraction'])} |")
    lines += ['', 'Öneri bulunmayan satırların ayak izi/rota ölçümleri boştur. Hata ayrıntıları ve bilinmeyen '
              'etiket kesişimleri JSON/CSV içindedir. Yöntem özetlerinin oran paydaları JSON içinde açıklanır.', '']
    (output/'summary.md').write_text('\n'.join(lines),encoding='utf-8')
    write_html(summary,output)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/start_batch'))
    args = parser.parse_args(argv)
    try:
        result = run_batch(args.protocol,args.output_dir)
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.error(str(error))
    print(args.output_dir/'summary.json')
    return 0 if result['completed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
