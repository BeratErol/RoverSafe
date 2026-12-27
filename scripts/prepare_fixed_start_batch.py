"""Bir gerçek veri görevi üzerinde önceden verilmiş başlangıç noktalarını karşılaştırır."""

import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from roversafe.start_area_batch import load_protocol
from roversafe.start_area_cli import input_paths
from roversafe.mission_constraints import MissionConfig
from roversafe.potsdam_data import sha256
from scripts.manifest_inputs import absolute_inputs


def prepare(protocol,points,destination):
    destination=Path(destination)
    if destination.exists() and any(destination.iterdir()): raise FileExistsError('Yeni çıktı klasörü gerekli.')
    config=json.loads(Path(points).read_text(encoding='utf-8'))
    _,cases=load_protocol(protocol)
    methods=[case for case in cases if case['mission_id']==config['source_mission_id']]
    if not methods or not config['points']: raise ValueError('Kaynak görev ve sabit başlangıç listesi gerekli.')
    for point in config['points']: MissionConfig(mode='assess_fixed_start',fixed_start_pixel=point)
    destination.mkdir(parents=True,exist_ok=True)
    rows=[]
    for number,point in enumerate(config['points'],1):
        for case in methods:
            source=Path(case['manifest'])
            spec=absolute_inputs(json.loads(source.read_text(encoding='utf-8')),source.parent)
            spec['mission'].update(mode='assess_fixed_start',fixed_start_pixel=point)
            mission_id=f'fixed_{number}'; name=mission_id+'_'+case['method']
            path=destination/(name+'.json')
            if path.resolve() in input_paths(source,spec): raise ValueError('Çıktı girişle çakışıyor.')
            path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
            rows.append({'id':name,'mission_id':mission_id,'method':case['method'],
                         'manifest':path.name,'reference_mask':case['reference_mask']})
    result={'description':config['description'],'source_protocol_sha256':sha256(protocol),
            'points_sha256':sha256(points),'cases':rows}
    path=destination/'study.json'; path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return path


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,default=Path('outputs/aerial_e2e_regions_inputs/study.json'))
    parser.add_argument('--points',type=Path,default=Path('configs/potsdam_fixed_start_points.json'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/aerial_fixed_inputs'))
    args=parser.parse_args()
    print(prepare(args.protocol,args.points,args.output_dir))
