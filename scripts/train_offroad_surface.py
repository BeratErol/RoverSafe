"""Yer kamerası doğal arazi modeli; sekans ayrımı, doğrulamada seçim ve dondurulmuş test."""

import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from roversafe.potsdam_data import sha256
from roversafe.rugd_data import load_manifest, iter_samples
from roversafe.surface_classification import FEATURE_VERSION,MULTISCALE_VERSION,FEATURE_COUNTS,feature_grid,SurfaceConfig,SurfacePredictor
from scripts.train_potsdam_surface import metric_counts,metrics
from scripts.improve_surface import choose


def fit(manifest, output, version):
    rng = np.random.default_rng(42)
    xs,ys,used = [],[],[]
    for sample,rgb,binary in iter_samples(manifest,'development'):
        labels = binary[::4,::4].copy()
        labels[:5] = labels[-5:] = -1
        labels[:,:5] = labels[:,-5:] = -1
        for factor in (.75,1.,1.25):
            bgr = cv2.cvtColor(np.clip(rgb.astype('float32')*factor,0,255).astype('uint8'),cv2.COLOR_RGB2BGR)
            features = feature_grid(bgr,4,version).reshape(-1,FEATURE_COUNTS[version])
            for code in (0,1):
                indices = np.flatnonzero(labels.ravel() == code)
                if len(indices):
                    chosen = rng.choice(indices,min(1024,len(indices)),replace=False)
                    xs.append(features[chosen]); ys.append(np.full(len(chosen),code,'uint8'))
        used.append(sample['id'])
    if not ys or len(np.unique(np.concatenate(ys))) != 2:
        raise ValueError('Doğal arazi eğitimi iki sınıfı da içermeli.')
    x,y = np.concatenate(xs),np.concatenate(ys)
    classifier = ExtraTreesClassifier(n_estimators=96,max_depth=22,min_samples_leaf=6,class_weight='balanced',random_state=42,n_jobs=2)
    classifier.fit(x,y)
    joblib.dump({'feature_version':version,'viewpoint':'ground','model':classifier},output,compress=3)
    record = {'training_split':'development','sample_ids':used,'manifest_sha256':sha256(manifest),
              'model_sha256':sha256(output),'feature_version':version,'viewpoint':'ground',
              'pixel_count':len(y),'class_counts':np.bincount(y).tolist(),'brightness_factors':[.75,1.,1.25],
              'parameters':classifier.get_params(),'note':'Ground-camera semantic target; not metric traversability or aerial validation.'}
    Path(output).with_suffix('.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(version,'trained',len(y),'pixels',flush=True)
    return record


def evaluate_split(manifest,predictors,split,thresholds):
    counts = {(name,t):np.zeros(4,'int64') for name in predictors for t in thresholds}
    used = []
    for sample,rgb,binary in iter_samples(manifest,split):
        image = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        for name,predictor in predictors.items():
            score = predictor.predict(image).probability
            for threshold in thresholds:
                counts[name,threshold] += metric_counts(score[20:-20,20:-20],binary[20:-20,20:-20],threshold)
        used.append(sample['id'])
    if not used:
        raise ValueError('Değerlendirme bölümü boş olamaz.')
    rows = []
    for (name,threshold),value in counts.items():
        tp,fp,fn,_ = value
        rows.append({'model':name,'threshold':threshold,**metrics(value),
                     'f1':float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0})
    return rows,used


def study(manifest,output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Doğal arazi eğitimi için yeni veya boş klasör seçin.')
    dataset = load_manifest(manifest)
    output.mkdir(parents=True,exist_ok=True)
    plan = {'manifest_sha256':sha256(manifest),'thresholds':[.5,.6,.7,.8,.9],
            'selection_rule':'maximum validation F1 with precision>=0.8 and recall>=0.4; otherwise maximum F1 with gate failure recorded',
            'feature_versions':[FEATURE_VERSION,MULTISCALE_VERSION],'previously_seen_external_sequences_excluded':dataset['selection'].get('excluded_seen_sequences',[]),
            'viewpoint':'ground','field_safety_validation':False}
    (output/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    predictors = {}
    for version in plan['feature_versions']:
        path = output/(version+'.joblib')
        fit(manifest,path,version)
        predictors[version] = SurfacePredictor(SurfaceConfig(model_path=str(path)))
    rows,used = evaluate_split(manifest,predictors,'validation',plan['thresholds'])
    best,passed = choose(rows)
    chosen = predictors[best['model']]
    selection = {'selection_split':'validation','selected_model':best['model'],
                 'selected_model_path':str(Path(chosen.config.model_path).resolve()),'model_sha256':chosen.model_sha256,
                 'threshold':best['threshold'],'feature_grid_step':4,'passes_validation_gate':passed,
                 'manifest_sha256':sha256(manifest),'candidates':rows,'validation_sample_ids':used,'test_read_before_selection':False,
                 'viewpoint':'ground'}
    (output/'selection.json').write_text(json.dumps(selection,indent=2,allow_nan=False),encoding='utf-8')
    # İlk test erişimi dondurulmuş seçim kaydından sonra yapılır.
    selected = {best['model']:chosen}
    tested,test_used = evaluate_split(manifest,selected,'test',[best['threshold']])
    result = {'selected':selection,'test':tested[0],'test_sample_ids':test_used,
              'test_sequence_ids':sorted({s['scene_id'] for s in dataset['samples'] if s['split'] == 'test'}),
              'passes_test_gate':(tested[0]['precision'] or 0) >= .8 and (tested[0]['recall'] or 0) >= .4,
              'selection_sha256':sha256(output/'selection.json'),
              'interpretation':'Sequence-held-out natural ground-camera images. Not aerial, site-independent or physical rover safety validation.'}
    (output/'test.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('data/datasets/rugd_split/manifest.json'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/offroad_study'))
    args = parser.parse_args()
    result = study(args.manifest,args.output_dir)
    print(json.dumps(result['test'],indent=2))
