"""Dondurulmuş hava modelini bağımsız test sekansında değerlendirir ve görselleştirir."""

import argparse
from html import escape
import json
from pathlib import Path
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from roversafe.potsdam_data import sha256
from roversafe.surface_classification import SurfaceConfig,SurfacePredictor
from scripts.train_potsdam_surface import metric_counts
from scripts.train_dense_aerial import f1_metrics


def evaluate(study,manifest,output):
    study,output=Path(study),Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError('Test çıktısı için yeni klasör gerekli.')
    if (study/'test.json').exists(): raise ValueError('Bu modelin bağımsız testi zaten kayıtlı; yeniden ayar yapılmaz.')
    selected=json.loads((study/'selection.json').read_text(encoding='utf-8'))
    if selected.get('validation_grid_step')!=1: raise ValueError('Üretim yolunda tam çözünürlük doğrulaması dondurulmalı.')
    if selected['model_sha256']!=sha256(selected['selected_model_path']): raise ValueError('Model dosyası değişmiş.')
    data=json.loads(Path(manifest).read_text(encoding='utf-8'))
    training=json.loads((study/'training.json').read_text(encoding='utf-8'))
    if data['split']!='external_test' or not data['samples']: raise ValueError('Dış test manifesti gerekli.')
    seen=training['natural_development_samples']+training['natural_validation_samples']
    scenes={s['scene_id'] for s in seen}; hashes={s['original_image_sha256'] for s in seen}
    if any(s['scene_id'] in scenes or s['original_image_sha256'] in hashes for s in data['samples']):
        raise ValueError('Test sekansı veya görüntüsü eğitim/doğrulamada kullanılmış.')
    predictor=SurfacePredictor(SurfaceConfig(model_path=selected['selected_model_path'],encoder_path=selected['encoder_path'],
        threshold=selected['threshold'],expected_viewpoint='aerial'))
    output.mkdir(parents=True,exist_ok=True)
    plan={'selection_sha256':sha256(study/'selection.json'),'manifest_sha256':sha256(manifest),
          'model_sha256':predictor.model_sha256,'encoder_sha256':predictor.encoder.sha256,
          'threshold':selected['threshold'],'evaluation_border_px':20,
          'test_ids':[s['id'] for s in data['samples']],'sequence_holdout':True,'independent_geographic_sites_verified':False}
    (output/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    total=np.zeros(4,'int64'); rows=[]; cards=[]; unknown_accepted=unknown_total=known_total=pixel_total=0
    for sample in data['samples']:
        if sha256(sample['image'])!=sample['image_sha256']: raise ValueError('Test görüntüsü değişmiş.')
        image=cv2.imdecode(np.fromfile(sample['image'],'uint8'),cv2.IMREAD_COLOR)
        tick=perf_counter(); score=predictor.predict(image).probability; seconds=perf_counter()-tick
        # Test etiketi yalnız tahminden sonra açılır, tahmin girdisi değildir.
        if sha256(sample['mask'])!=sample['mask_sha256']: raise ValueError('Test etiketi değişmiş.')
        label=cv2.imdecode(np.fromfile(sample['mask'],'uint8'),cv2.IMREAD_UNCHANGED)
        binary=np.where(label==255,-1,label==0).astype('int8')
        if score.shape!=binary.shape: raise ValueError('Tahmin/etiket boyutları uyuşmuyor.')
        counts=metric_counts(score[20:-20,20:-20],binary[20:-20,20:-20],selected['threshold']); total+=counts
        prediction=score>=selected['threshold']; unknown=binary<0
        unknown_accepted+=int((prediction & unknown)[20:-20,20:-20].sum())
        unknown_total+=int(unknown[20:-20,20:-20].sum()); known_total+=int((~unknown)[20:-20,20:-20].sum())
        pixel_total+=int(binary[20:-20,20:-20].size)
        rows.append({'id':sample['id'],**f1_metrics(counts),'seconds':seconds})
        painted=image.copy(); painted[prediction & (binary==1)]=(40,200,40)
        painted[prediction & (binary==0)]=(40,40,220); painted[~prediction & (binary==1)]=(230,100,20); painted[unknown]=(120,120,120)
        reference=np.zeros_like(image); reference[binary==1]=(40,200,40); reference[unknown]=(120,120,120)
        panel=np.hstack((image,reference,cv2.addWeighted(image,.4,painted,.6,0)))
        filename=sample['id']+'.png'; cv2.imencode('.png',panel)[1].tofile(output/filename)
        cards.append(f'<article><h2>{escape(sample["id"])}</h2><img loading="lazy" src="{escape(filename,quote=True)}"></article>')
        print('External test',sample['id'],len(rows),'/',len(data['samples']),flush=True)
    result={**plan,'test':f1_metrics(total),'test_sample_ids':plan['test_ids'],'per_image':rows,
            'passes_test_gate':False,'known_fraction':known_total/pixel_total,
            'unknown_acceptance_fraction':unknown_accepted/unknown_total if unknown_total else None,
            'interpretation':'Independent recording sequence, SAM3-assisted semantic annotations, not physical rover safety or an independent-site benchmark.'}
    result['passes_test_gate']=(result['test']['precision'] or 0)>=.8 and (result['test']['recall'] or 0)>=.4
    encoded=json.dumps(result,indent=2,allow_nan=False)
    (output/'test.json').write_text(encoded,encoding='utf-8')
    (study/'test.json').write_text(encoded,encoding='utf-8')
    page='<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Bağımsız hava testi</title>'
    page+='<style>body{font:16px system-ui;background:#101820;color:#eef3f5;max-width:1500px;margin:24px auto;padding:16px}img{width:100%}pre{white-space:pre-wrap}article{margin:24px 0}</style>'
    page+='<h1>Bağımsız doğal arazi hava testi</h1><p>Sol: RGB. Orta: referans zemin. Sağ: model karşılaştırması. Yeşil doğru kabul, kırmızı yanlış kabul, mavi kaçırılan zemin, gri bilinmeyen. Bilinmeyen alanlar başarı puanına katılmaz.</p>'
    page+='<pre>'+escape(json.dumps({k:v for k,v in result.items() if k!='per_image'},indent=2))+'</pre>'+''.join(cards)+'</html>'
    (output/'report.html').write_text(page,encoding='utf-8')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,default=Path('data/datasets/agt_cv_split/external_test/manifest.json'))
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    result=evaluate(args.study,args.manifest,args.output_dir)
    print(json.dumps(result['test'],indent=2))
