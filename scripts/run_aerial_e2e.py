"""Sabit gerçek veri görevlerinde referans, eski/yeni model ve YOLO zincirini karşılaştırır."""

import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_potsdam_missions import prepare
from scripts.create_native_start_manifest import create
from roversafe.start_area_batch import run_batch


def run(study,missions,inputs,output):
    study,inputs=Path(study),Path(inputs)
    selected=json.loads((study/'selection.json').read_text(encoding='utf-8'))
    path=prepare(Path('data/datasets/potsdam'),inputs,Path(missions),Path(selected['selected_model_path']),
        study/'selection.json',Path('outputs/dense_expanded_protocol.json'),Path('models/yolo11n.pt'),
        rover_profile_path=Path('configs/rover_husky_a200.json'))
    protocol=json.loads(path.read_text(encoding='utf-8'))
    for case in protocol['cases']:
        if case['method']=='predicted': case['method']='improved'
        if case['method']=='predicted_yolo': case['method']='improved_yolo'
    references=[case for case in protocol['cases'] if case['method']=='reference']
    for case in references:
        folder=inputs/case['mission_id']
        create(folder/'reference.json',folder/'baseline.json',Path('outputs/context_aerial/surface_context.joblib'),
               Path('outputs/context_aerial/selection.json'),Path('outputs/potsdam_native_study/protocol.json'))
        protocol['cases'].append({'id':case['mission_id']+'_baseline','mission_id':case['mission_id'],
            'method':'baseline','manifest':case['mission_id']+'/baseline.json','reference_mask':case['reference_mask']})
    protocol['description']='Fixed real-image/DSM missions with published Husky dimensions; reference labels are evaluation/comparison inputs, never prediction inputs.'
    protocol['model_quality_gate_passed']=selected['passes_validation_gate']
    protocol['physical_field_test_performed']=False
    path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return run_batch(path,Path(output))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=Path('outputs/dense_aerial_full'))
    parser.add_argument('--missions',type=Path,default=Path('configs/potsdam_region_missions.json'))
    parser.add_argument('--inputs',type=Path,default=Path('outputs/aerial_e2e_inputs'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/aerial_e2e'))
    args=parser.parse_args()
    result=run(args.study,args.missions,args.inputs,args.output_dir)
    print(args.output_dir/'report.html')
    raise SystemExit(0 if result['completed'] else 1)
