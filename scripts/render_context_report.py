"""Dondurulmuş modellerin yeni doğal arazi testindeki tahminlerini görsel rapora aktarır."""

import argparse
from html import escape
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image
from roversafe.potsdam_data import sha256
from roversafe.surface_classification import SurfaceConfig,SurfacePredictor
from scripts.train_potsdam_surface import metric_counts,metrics


def render(manifest, study, baseline_study, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Görsel inceleme için yeni veya boş bir klasör seçin.')
    dataset = json.loads(Path(manifest).read_text(encoding='utf-8'))
    predictors = {}
    selections = {}
    for name,folder in (('color_texture',baseline_study),('context',study)):
        path = Path(folder)/'selection.json'
        selected = json.loads(path.read_text(encoding='utf-8'))
        if selected.get('selection_split') != 'validation' or sha256(selected['selected_model_path']) != selected['model_sha256']:
            raise ValueError('Dondurulmuş model seçimi uyuşmuyor.')
        predictors[name] = SurfacePredictor(SurfaceConfig(model_path=selected['selected_model_path'],
                encoder_path=selected.get('encoder_path'),threshold=selected['threshold'],expected_viewpoint='ground'))
        selections[name] = {'selection_sha256':sha256(path),'threshold':selected['threshold'],'model_sha256':selected['model_sha256']}
    counts = {name:np.zeros(4,'int64') for name in predictors}
    cards = []
    output.mkdir(parents=True,exist_ok=True)
    for sample in dataset['samples']:
        if sha256(sample['image']) != sample['image_sha256'] or sha256(sample['mask']) != sample['mask_sha256']:
            raise ValueError('Rapor veri özeti uyuşmuyor.')
        with Image.open(sample['image']) as stream: rgb = np.array(stream.convert('RGB'))
        with Image.open(sample['mask']) as stream: label = np.array(stream)
        binary = np.full(label.shape,-1,'int8')
        binary[np.isin(label,dataset['class_policy']['target'])] = 1
        binary[np.isin(label,dataset['class_policy']['risk'])] = 0
        bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
        panels = [bgr]
        for name,predictor in predictors.items():
            score = predictor.predict(bgr).probability
            counts[name] += metric_counts(score[20:-20,20:-20],binary[20:-20,20:-20],predictor.config.threshold)
            prediction = score >= predictor.config.threshold
            painted = bgr.copy()
            painted[prediction & (binary == 1)] = (40,200,40)
            painted[prediction & (binary == 0)] = (40,40,220)
            painted[~prediction & (binary == 1)] = (230,100,20)
            painted[binary < 0] = (120,120,120)
            panels.append(cv2.addWeighted(bgr,.4,painted,.6,0))
        panel = np.hstack(panels)
        for index,name in enumerate(['RGB',*predictors]):
            cv2.rectangle(panel,(index*bgr.shape[1],0),((index+1)*bgr.shape[1],30),(20,20,20),-1)
            cv2.putText(panel,name,(index*bgr.shape[1]+8,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        filename = sample['id']+'.png'
        cv2.imencode('.png',panel)[1].tofile(output/filename)
        cards.append(f'<article><h2>{escape(sample["id"])}</h2><a href="{escape(filename,quote=True)}"><img loading="lazy" src="{escape(filename,quote=True)}"></a></article>')
    table = []
    summary = {'replay_only_no_refit_or_threshold_change':True,'manifest_sha256':sha256(manifest),'models':{}}
    for name,values in counts.items():
        summary['models'][name] = {**metrics(values),**selections[name]}
        row = summary['models'][name]
        table.append('<tr><td>'+name+'</td>'+''.join(f'<td>{row[key]:.4f}</td>' if row[key] is not None else '<td>—</td>' for key in ('threshold','precision','recall','iou'))+'</tr>')
    page = '<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RoverSafe doğal arazi kontrolü</title>'
    page += '<style>body{font:16px system-ui;background:#101820;color:#eef3f5;max-width:1400px;margin:24px auto;padding:16px}img{width:100%}article{background:#20303b;padding:16px;margin:20px 0;border-radius:8px}td,th{padding:10px;text-align:left;border-bottom:1px solid #668}a{color:#9de}</style>'
    page += '<h1>Doğal arazi model karşılaştırması</h1><p>Yer kamerasından ayrık test sekansları. Drone, metre tabanlı rota veya fiziksel rover güvenliği doğrulaması değildir.</p>'
    page += '<p>Yeşil: doğru hedef kabulü. Kırmızı: hedef dışı kabul. Mavi: kaçırılan hedef. Gri: bilinmeyen etiket. Ölçümlerde görüntü kenarından 20 piksel dışlanır. Eğitim ve eşik seçimi tekrarlanmadı.</p>'
    page += '<table><tr><th>Model</th><th>Eşik</th><th>Precision</th><th>Recall</th><th>IoU</th></tr>'+''.join(table)+'</table>'+''.join(cards)+'</html>'
    (output/'report.html').write_text(page,encoding='utf-8')
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('data/datasets/rugd_fresh_context/manifest.json'))
    parser.add_argument('--study',type=Path,default=Path('outputs/context_ground'))
    parser.add_argument('--baseline-study',type=Path,default=Path('outputs/offroad_study'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/context_ground_review'))
    args = parser.parse_args()
    render(args.manifest,args.study,args.baseline_study,args.output_dir)
