"""AGT-CV arşivlerinden sabit zaman örneklemeli, ayrı sekanslı hava verisi hazırlar."""

import argparse
import json
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from roversafe.agt_cv_data import decode_annotation,TARGET,UNKNOWN
from roversafe.potsdam_data import sha256
from scripts.download_agt_cv import index_archive,extract_member

SEQUENCES={'development':('20260318_141807',32),'validation':('20260318_142502',16),
           'external_test':('20260318_140904',16)}


def prepare(root,split):
    sequence,count=SEQUENCES[split]
    root=Path(root)/split
    root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists(): raise FileExistsError('Mevcut veri manifesti değiştirilmez.')
    url=f'https://research.coe.drexel.edu/shared/ece/imaple/AGT-CV/{sequence}_dataset.rar'
    index_path=root/'archive_index.json'
    index=json.loads(index_path.read_text(encoding='utf-8')) if index_path.exists() else index_archive(index_path,url)
    annotations=sorted((e for e in index['entries'] if re.fullmatch(
        rf'drone_frames/sensor_record_{sequence}_dataset_drone_frames/annotations/drone_frame_[0-9]{{6}}\.json',e['name'])),key=lambda e:e['name'])
    # Şema için incelenen ilk kare ve uç kareler bütün bölümlerden çıkarılır.
    candidates=annotations[20:-20]
    if len(candidates)<count: raise ValueError('Sabit örnekleme için yeterli anotasyon yok.')
    selected=[candidates[i] for i in np.linspace(0,len(candidates)-1,count).round().astype(int)]
    plan={'source_url':url,'sequence':sequence,'split':split,'sample_count':count,'max_image_side':960,
          'sampling':'uniform index over canonical annotations, excluding first/last 20 frames',
          'selected_annotations':[e['name'] for e in selected],
          'target_classes':sorted(TARGET),'unknown_classes':sorted(UNKNOWN),
          'unannotated':'unknown','overlap_policy':'risk overrides target',
          'independence':'Separate recording sequences, not a claim of geographically independent sites.'}
    plan_path=root/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text(encoding='utf-8')) != plan:
        raise ValueError('Önceden sabitlenen veri seçimi değiştirilemez.')
    plan_path.write_text(json.dumps(plan,indent=2),encoding='utf-8')
    by_name={e['name']:e for e in index['entries']}
    records=[]
    for entry in selected:
        stem=Path(entry['name']).stem
        annotation=root/'annotations'/(stem+'.json')
        image=root/'originals'/(stem+'.jpg')
        if not annotation.exists(): extract_member(index,entry,annotation)
        raw=by_name['drone_frames/'+stem+'.jpg']
        if not image.exists(): extract_member(index,raw,image)
        spec=json.loads(annotation.read_text(encoding='utf-8'))
        rgb=cv2.imdecode(np.fromfile(image,dtype='uint8'),cv2.IMREAD_COLOR)
        label=decode_annotation(spec)
        if rgb is None or label.shape != rgb.shape[:2]: raise ValueError('Görüntü ve COCO boyutları uyuşmuyor.')
        scale=min(1.,960/max(rgb.shape[:2]))
        shape=(round(rgb.shape[1]*scale),round(rgb.shape[0]*scale))
        rgb=cv2.resize(rgb,shape,interpolation=cv2.INTER_AREA)
        label=cv2.resize(label,shape,interpolation=cv2.INTER_NEAREST)
        image_path,mask_path=root/'images'/(stem+'.png'),root/'masks'/(stem+'.png')
        for path,array in ((image_path,rgb),(mask_path,np.where(label<0,255,label.astype('int16')).astype('uint8'))):
            path.parent.mkdir(parents=True,exist_ok=True)
            cv2.imencode('.png',array)[1].tofile(path)
        records.append({'id':sequence+'_'+stem,'scene_id':sequence,'split':split,
                        'image':str(image_path.resolve()),'mask':str(mask_path.resolve()),
                        'image_sha256':sha256(image_path),'mask_sha256':sha256(mask_path),
                        'original_image_sha256':sha256(image),'annotation_sha256':sha256(annotation)})
        print(split,stem,len(records),'/',count,flush=True)
    manifest={'dataset':'AGT-CV','viewpoint':'aerial','split':split,'samples':records,
              'class_policy':{'target':[0],'risk':[5],'unknown':[255]},'plan_sha256':sha256(plan_path),
              'official_source':'https://www.cs.drexel.edu/imaple/AGT-CV/',
              'annotation_origin':'SAM3-assisted COCO annotations; author-reported manual review, no independent physical safety labels.',
              'limitations':plan['independence']+' No aligned drone DSM is provided by this subset.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return root/'manifest.json'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data/datasets/agt_cv_split'))
    parser.add_argument('--split',choices=list(SEQUENCES),required=True)
    args=parser.parse_args()
    print(prepare(args.output_dir,args.split))
