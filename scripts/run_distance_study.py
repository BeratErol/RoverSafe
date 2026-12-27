"""Asgari başlangıç–çıkış mesafelerini aynı sabit arazi ve çıkış üzerinde çalıştırır."""

import argparse
import json
from pathlib import Path
import sys
from html import escape
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import rasterio
from roversafe.mission_constraints import MissionConfig
from scripts.create_start_area_sample import prepare
from scripts.manifest_inputs import absolute_inputs
from roversafe.start_area_batch import load_protocol,run_batch
from roversafe.potsdam_data import sha256


def write_distance_report(summary,output):
    output=Path(output)
    rows=[]
    for row in summary['results']:
        result_path=output/'results'/row['id']/'result.json'
        result=json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else None
        best=result['best'] if result else None
        required=result['mission']['min_start_exit_distance_m'] if result else None
        meets=(best['distance_to_exit_m']>=required and best['route_length_m']>=required) if best else None
        rows.append({'id':row['id'],'method':row['method'],'status':row['status'],
                     'required_separation_m':required,'selected_separation_m':best['distance_to_exit_m'] if best else None,
                     'route_length_m':best['route_length_m'] if best else None,'meets_distance':meets,
                     'route_non_target_fraction':(row.get('metrics') or {}).get('route_non_target_fraction'),
                     'result_sha256':sha256(result_path) if result else None})
    report={'source_summary_sha256':sha256(output/'results'/'summary.json'),
            'checks_passed':summary['completed'] and all(row['meets_distance'] is not False for row in rows),'results':rows}
    (output/'distance_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    def number(value): return '—' if value is None else f'{value:.2f}'
    table=[]
    for row in rows:
        values=[escape(row['method']),number(row['required_separation_m']),number(row['selected_separation_m']),
                number(row['route_length_m']),escape(row['status']),number(row['route_non_target_fraction'])]
        link=f'<a href="results/{escape(row["id"],quote=True)}/result.json">JSON</a>'
        table.append('<tr>'+''.join('<td>'+value+'</td>' for value in values)+'<td>'+link+'</td></tr>')
    page='<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoverSafe mesafe deneyi</title>'
    page+='<style>body{font:16px system-ui;background:#101820;color:#eef3f5;max-width:1400px;margin:24px auto;padding:18px}a{color:#9de}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #567;text-align:left}.scroll{overflow:auto}</style>'
    page+='<h1>Başlangıç–çıkış mesafesi deneyi</h1><p>'+escape(summary['protocol']['description'])+'</p>'
    page+='<p>Asgari mesafe, metre cinsinden düz çizgi ayrımıdır. Rota uzunluğu bunun altına inemez. Mesafe karşılanamıyorsa kısa rotaya dönülmez. Ret sonucu fiziksel saha başarısı sayılmaz.</p>'
    page+='<p><a href="results/report.html">Görseller ve ayrıntılı konum kontrolleri</a> · <a href="distance_summary.json">Mesafe kaydı</a></p><div class="scroll"><table><tr><th>Yöntem</th><th>Asgari ayrım (m)</th><th>Seçilen ayrım (m)</th><th>Rota (m)</th><th>Durum</th><th>Rota hedef dışı oranı</th><th>Kayıt</th></tr>'
    page+=''.join(table)+'</table></div></html>'
    (output/'report.html').write_text(page,encoding='utf-8')
    return report


def run(output,distances=(0,2,5,20),source_protocol=None,mission_id='west_road'):
    distances=tuple(distances)
    if not distances or len(set(distances)) != len(distances): raise ValueError('Mesafeler boş olmayan tekil değerler olmalı.')
    for distance in distances: MissionConfig(exit_pixel=(1,1),min_start_exit_distance_m=distance)
    output=Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError('Yeni veya boş çıktı klasörü gerekli.')
    output.mkdir(parents=True,exist_ok=True)
    if source_protocol:
        _,all_cases=load_protocol(source_protocol)
        sources=[case for case in all_cases if case['mission_id']==mission_id]
        if not sources: raise ValueError('Kaynak görev bulunamadı.')
        description='Real-data distance requirements on the same frozen inputs and exit; failed requirements are retained.'
    else:
        manifest=prepare(output/'synthetic_inputs','flat')
        with rasterio.open(manifest.parent/'start_zone.tif','r+') as dst:
            dst.write(np.ones((1,dst.height,dst.width),'uint8'))
        spec=json.loads(manifest.read_text(encoding='utf-8'))
        spec['mission']['exit_pixel']=[80,60]
        manifest.write_text(json.dumps(spec,indent=2),encoding='utf-8')
        sources=[{'manifest':str(manifest.resolve()),'method':'reference',
                  'reference_mask':str((manifest.parent/'ground_mask.tif').resolve())}]
        description='Synthetic software study; full start zone and central exit compare short unconstrained routes with required start separation. Not field validation.'
    folder=output/'missions'; folder.mkdir()
    cases=[]
    for index,distance in enumerate(distances):
        for source in sources:
            path=Path(source['manifest'])
            spec=absolute_inputs(json.loads(path.read_text(encoding='utf-8')),path.parent)
            spec['mission']['min_start_exit_distance_m']=distance
            MissionConfig(**spec['mission'])
            name=f'distance_{index}_{source["method"]}'
            (folder/(name+'.json')).write_text(json.dumps(spec,indent=2),encoding='utf-8')
            case={'id':name,'mission_id':f'distance_{index}','method':source['method'],'manifest':f'missions/{name}.json'}
            if source.get('reference_mask'): case['reference_mask']=source['reference_mask']
            cases.append(case)
    protocol=output/'study.json'
    protocol.write_text(json.dumps({'description':description,'minimum_straight_line_distances_m':distances,
                                   'cases':cases},indent=2),encoding='utf-8')
    summary=run_batch(protocol,output/'results')
    for row in summary['results']:
        if not row['proposal']: continue
        result=json.loads((output/'results'/row['id']/'result.json').read_text(encoding='utf-8'))
        required=result['mission']['min_start_exit_distance_m']
        if result['best']['distance_to_exit_m']<required or result['best']['route_length_m']<required:
            raise RuntimeError('Mesafe gereksinimini karşılamayan öneri üretildi.')
    write_distance_report(summary,output)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/distance_study'))
    parser.add_argument('--distances',type=float,nargs='+',default=[0,2,5,20])
    parser.add_argument('--source-protocol',type=Path)
    parser.add_argument('--mission-id',default='west_road')
    parser.add_argument('--report-only',action='store_true',help='Mevcut sonuçlardan çıkarım çalıştırmadan mesafe raporu üretir')
    args=parser.parse_args()
    if args.report_only:
        summary=json.loads((args.output_dir/'results/summary.json').read_text(encoding='utf-8'))
        result=write_distance_report(summary,args.output_dir)
        passed=result['checks_passed']
    else:
        result=run(args.output_dir,args.distances,args.source_protocol,args.mission_id)
        passed=result['completed']
    print(args.output_dir/'report.html')
    raise SystemExit(0 if passed else 1)
