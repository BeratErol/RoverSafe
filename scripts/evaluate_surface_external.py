"""Dondurulmuş seçimi doğal arazi görüntülerinde eşik ayarlamadan değerlendirir."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image
from roversafe.potsdam_data import sha256
from scripts.train_potsdam_surface import metric_counts, metrics
from roversafe.surface_classification import SurfaceConfig, SurfacePredictor


def evaluate(manifest_path, selection_path, baseline, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Dış değerlendirme için yeni veya boş klasör seçin.')
    dataset = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    selection = json.loads(Path(selection_path).read_text(encoding='utf-8'))
    if (dataset.get('split') != 'external_test' or selection.get('selection_split') != 'validation'
            or sha256(selection['selected_model_path']) != selection['model_sha256']):
        raise ValueError('Dış veri bölümü veya dondurulmuş model seçimi uyuşmuyor.')
    rows_v1 = [row for row in selection['candidates'] if row['model'] == 'native_v1']
    v1 = max(rows_v1,key=lambda row:(row['f1'],row['precision'] or 0,row['threshold']))
    predictors = {'old_operating_point':SurfacePredictor(SurfaceConfig(model_path=str(baseline),threshold=.9)),
                  'v1_validation_f1':SurfacePredictor(SurfaceConfig(model_path=str(baseline),threshold=v1['threshold'])),
                  'selected_validation_f1':SurfacePredictor(SurfaceConfig(model_path=selection['selected_model_path'],threshold=selection['threshold']))}
    policy = dataset['class_policy']
    if any(set(policy[a]) & set(policy[b]) for a,b in (('target','risk'),('target','unknown'),('risk','unknown'))):
        raise ValueError('Etiket politikası sınıfları çakışıyor.')
    totals = {name:np.zeros(4,'int64') for name in predictors}
    scenes = {name:{} for name in predictors}
    rows,ids = [],set()
    output.mkdir(parents=True,exist_ok=True)
    for sample in dataset['samples']:
        if sample['id'] in ids:
            raise ValueError('Tekrar eden dış örnek kimliği.')
        ids.add(sample['id'])
        if sha256(sample['image']) != sample['image_sha256'] or sha256(sample['mask']) != sample['mask_sha256']:
            raise ValueError('Dış değerlendirme dosyası özeti uyuşmuyor.')
        with Image.open(sample['image']) as source:
            rgb = np.array(source.convert('RGB'))
        with Image.open(sample['mask']) as source:
            labels = np.array(source)
        if labels.shape != rgb.shape[:2] or not np.isin(labels,sum(policy.values(),[])).all():
            raise ValueError('Dış görüntü/maske boyutu veya etiket kodları geçersiz.')
        binary = np.full(labels.shape,-1,'int8')
        binary[np.isin(labels,policy['target'])] = 1
        binary[np.isin(labels,policy['risk'])] = 0
        bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        panels = [bgr.copy()]
        for name,predictor in predictors.items():
            score = predictor.predict(bgr).probability
            counts = metric_counts(score,binary,predictor.config.threshold)
            totals[name] += counts
            scenes[name].setdefault(sample['scene_id'],np.zeros(4,'int64'))
            scenes[name][sample['scene_id']] += counts
            row = {'id':sample['id'],'scene_id':sample['scene_id'],'model':name,**metrics(counts),
                   'unknown_pixels':int((binary < 0).sum())}
            row['f1'] = float(2*counts[0]/(2*counts[0]+counts[1]+counts[2])) if 2*counts[0]+counts[1]+counts[2] else 0
            rows.append(row)
            painted = bgr.copy()
            painted[(score >= predictor.config.threshold) & (binary == 1)] = (40,200,40)
            painted[(score >= predictor.config.threshold) & (binary == 0)] = (40,40,220)
            painted[binary < 0] = (120,120,120)
            panels.append(cv2.addWeighted(bgr,.5,painted,.5,0))
        panel = np.hstack(panels)
        for index,name in enumerate(['RGB',*predictors]):
            cv2.rectangle(panel,(index*bgr.shape[1],0),((index+1)*bgr.shape[1],32),(20,20,20),-1)
            cv2.putText(panel,name,(index*bgr.shape[1]+8,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        cv2.imencode('.png',panel)[1].tofile(output/(sample['id']+'.png'))
        print(sample['id'],'evaluated',flush=True)
    summary = {'kind':'external_natural_terrain_semantic_stress_test','dataset':dataset['dataset'],
               'sample_count':len(ids),'sequence_count':len({row['scene_id'] for row in rows}),
               'manifest_sha256':sha256(manifest_path),'selection_sha256':sha256(selection_path),
               'threshold_tuning_on_external':False,'models':{},'per_sample':rows,
               'interpretation':'Ground-camera natural terrain, not drone orthophoto or physical rover verification. Small deterministic external sample; no metric footprint/route safety score.'}
    for name,predictor in predictors.items():
        counts = totals[name]
        summary['models'][name] = {**metrics(counts),'threshold':predictor.config.threshold,
             'f1':float(2*counts[0]/(2*counts[0]+counts[1]+counts[2])) if 2*counts[0]+counts[1]+counts[2] else 0,
             'model_sha256':predictor.model_sha256,'feature_version':predictor.feature_version,
             'per_sequence':{scene:metrics(value) for scene,value in scenes[name].items()}}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    lines = ['# Bağımsız doğal arazi görüntü değerlendirmesi','',summary['interpretation'],'',
             '| Yöntem | Eşik | Precision | Recall | IoU | F1 |','| --- | --- | --- | --- | --- | --- |']
    for name,values in summary['models'].items():
        lines.append('| '+name+' | '+str(values['threshold'])+' | '+' | '.join('—' if values[key] is None else f'{values[key]:.4f}' for key in ('precision','recall','iou','f1'))+' |')
    lines += ['', 'Yeşil: hedef sınıfla örtüşen kabul. Kırmızı: hedef dışı kabul. Gri: değerlendirme dışında bilinmeyen etiket. '
              'Eşikler yalnız önceki doğrulamada seçildi; bu sonuçlara göre değiştirilmedi.','']
    for sample in dataset['samples']:
        lines.append(f"![{sample['id']}]({sample['id']}.png)")
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('data/datasets/rugd_external/manifest.json'))
    parser.add_argument('--selection',type=Path,default=Path('outputs/surface_improvement/selection.json'))
    parser.add_argument('--baseline',type=Path,default=Path('models/surface_potsdam.joblib'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/rugd_external_evaluation'))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest,args.selection,args.baseline,args.output_dir)['models'],indent=2))
