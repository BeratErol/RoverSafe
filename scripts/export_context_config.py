"""Doğrulama ve test eşiğini geçen bağlam modelini açık bakış açısıyla yapılandırır."""

import argparse
import json
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from roversafe.potsdam_data import sha256
from scripts.assess_readiness import model_check


def export(study, destination, project_root):
    study,destination,project_root = Path(study),Path(destination),Path(project_root).resolve()
    selection_path = study/'selection.json'
    selected = json.loads(selection_path.read_text(encoding='utf-8'))
    test = json.loads((study/'test.json').read_text(encoding='utf-8'))
    if (not model_check(study)['passed']
            or not selected['passes_validation_gate'] or not test['passes_test_gate']
            or test['selection_sha256'] != sha256(selection_path)
            or sha256(selected['selected_model_path']) != selected['model_sha256']
            or sha256(selected['encoder_path']) != selected['encoder_sha256']):
        raise ValueError('Model/kodlayıcı kaydı veya doğrulama/test kabul koşulu karşılanmıyor; profil yayımlanmadı.')
    config = {'surface':{'model_path':Path(os.path.relpath(selected['selected_model_path'],project_root)).as_posix(),
                         'encoder_path':Path(os.path.relpath(selected['encoder_path'],project_root)).as_posix(),
                         'threshold':selected['threshold'],'grid_step':selected['feature_grid_step'],
                         'expected_viewpoint':selected['viewpoint']}}
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps(config,indent=2),encoding='utf-8')
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    print(export(args.study,args.output,Path(__file__).resolve().parents[1]))
