"""Üretim tahmin yolunda iki doğrulama alanıyla eşiği testten önce dondurur."""

import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from roversafe.potsdam_data import iter_patches,sha256
from roversafe.surface_classification import SurfaceConfig,SurfacePredictor
from scripts.train_potsdam_surface import metric_counts
from scripts.train_dense_aerial import f1_metrics
from scripts.train_dense_mixed import choose_domains


def freeze(study,protocol,natural_validation):
    study=Path(study); selection_path=study/'selection.json'
    selected=json.loads(selection_path.read_text(encoding='utf-8'))
    if any((study/name).exists() for name in ('test.json','selection_grid4.json')):
        raise ValueError('Tam çözünürlük seçimi testten önce bir kez yapılır.')
    if selected['model_sha256']!=sha256(selected['selected_model_path']) or selected['protocol_sha256']!=sha256(protocol):
        raise ValueError('Model/protokol seçimi uyuşmuyor.')
    spec=json.loads(Path(natural_validation).read_text(encoding='utf-8'))
    if spec['split']!='validation' or sha256(natural_validation)!=selected['validation_manifest_sha256']:
        raise ValueError('Sabit doğal doğrulama manifesti gerekli.')
    predictor=SurfacePredictor(SurfaceConfig(model_path=selected['selected_model_path'],encoder_path=selected['encoder_path'],expected_viewpoint='aerial'))
    totals={t:{domain:np.zeros(4,'int64') for domain in ('urban','natural')} for t in (.5,.6,.7,.8,.9)}
    ids={'urban':[],'natural':[]}
    def measure(image,binary,domain,name):
        score=predictor.predict(image).probability
        for threshold in totals:
            totals[threshold][domain]+=metric_counts(score[20:-20,20:-20],binary[20:-20,20:-20],threshold)
        ids[domain].append(name)
        if len(ids[domain])%10==0: print('Full validation',domain,len(ids[domain]),flush=True)
    for tile,crop,rgb,binary,_ in iter_patches(protocol,'validation'):
        measure(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),binary,'urban',f'{tile}_{crop[0]}_{crop[1]}')
    for sample in spec['samples']:
        if sha256(sample['image'])!=sample['image_sha256'] or sha256(sample['mask'])!=sample['mask_sha256']:
            raise ValueError('Doğal doğrulama verisi değişmiş.')
        image=cv2.imdecode(np.fromfile(sample['image'],'uint8'),cv2.IMREAD_COLOR)
        label=cv2.imdecode(np.fromfile(sample['mask'],'uint8'),cv2.IMREAD_UNCHANGED)
        binary=np.where(label==255,-1,label==0).astype('int8')
        measure(image,binary,'natural',sample['id'])
    rows=[{'model':selected['feature_version'],'threshold':t,
           'domains':{d:f1_metrics(v) for d,v in values.items()},**f1_metrics(sum(values.values()))} for t,values in totals.items()]
    best,passed=choose_domains(rows)
    original=selection_path.read_bytes()
    selected.update(selection_source_sha256=sha256(selection_path),threshold=best['threshold'],candidates=rows,
                    passes_validation_gate=passed,validation_grid_step=1,validation_image_ids=ids,
                    note='Frozen on full-resolution validation using production tiled inference; test not accessed.')
    (study/'selection_grid4.json').write_bytes(original)
    selection_path.write_text(json.dumps(selected,indent=2),encoding='utf-8')
    print('Full-resolution validation',passed,json.dumps(best),flush=True)
    return selected


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=Path('outputs/dense_expanded_protocol.json'))
    parser.add_argument('--validation',type=Path,default=Path('data/datasets/agt_cv_split/validation/manifest.json'))
    args=parser.parse_args()
    freeze(args.study,args.protocol,args.validation)
