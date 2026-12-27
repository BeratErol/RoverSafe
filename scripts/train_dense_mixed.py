"""Kentsel ve doğal hava verisini birleştirir; iki doğrulama alanını ayrı denetler."""

import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from roversafe.context_features import ContextEncoder
from roversafe.dense_surface import make_head,DENSE_VERSION
from roversafe.potsdam_data import sha256
from scripts.train_dense_aerial import f1_metrics
from scripts.train_potsdam_surface import metric_counts


def choose_domains(rows):
    def passed(row):
        return all((v['precision'] or 0)>=.8 and (v['recall'] or 0)>=.4 for v in row['domains'].values())
    acceptable=[row for row in rows if passed(row)]
    best=max(acceptable or rows,key=lambda row:(np.mean([v['f1'] for v in row['domains'].values()]),row['threshold']))
    return best,bool(acceptable)


def study(base_study,protocol,development,validation,weights,output,epochs=24):
    base_study,output=Path(base_study),Path(output)
    if output.exists() and any(output.iterdir()): raise FileExistsError('Yeni veya boş eğitim klasörü gerekli.')
    base=json.loads((base_study/'plan.json').read_text(encoding='utf-8'))
    if base['protocol_sha256'] != sha256(protocol) or base['encoder_sha256'] != sha256(weights):
        raise ValueError('Kaynak özellik önbelleği protokol/kodlayıcı ile uyuşmuyor.')
    specs=[json.loads(Path(path).read_text(encoding='utf-8')) for path in (development,validation)]
    if specs[0]['split'] != 'development' or specs[1]['split'] != 'validation':
        raise ValueError('Doğal veri geliştirme ve doğrulama olarak ayrılmalı.')
    if set(s['scene_id'] for s in specs[0]['samples']) & set(s['scene_id'] for s in specs[1]['samples']):
        raise ValueError('Doğal veri sekansları bölümler arasında ayrı olmalı.')
    hashes=[{s['original_image_sha256'] for s in spec['samples']} for spec in specs]
    if hashes[0]&hashes[1]: raise ValueError('Bölümler arasında aynı doğal görüntü var.')
    output.mkdir(parents=True,exist_ok=True)
    cache=output/'cache'; cache.mkdir()
    plan={'protocol_sha256':sha256(protocol),'encoder_sha256':sha256(weights),'epochs':epochs,'seed':42,
          'development_manifest_sha256':sha256(development),'validation_manifest_sha256':sha256(validation),
          'thresholds':[.5,.6,.7,.8,.9],
          'selection_rule':'Both urban and natural validation precision>=0.8 and recall>=0.4; maximize macro F1, else failed gate.',
          'natural_target':['trail','gravel','concrete','asphalt'],'risk':'all other annotated visible classes except sky',
          'scope':'binary semantic surface proxy; not physical safety','external_test_read':False}
    (output/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    torch.set_num_threads(2); torch.manual_seed(42); rng=np.random.default_rng(42)
    encoder=ContextEncoder(weights)
    records={'development':[],'validation':[]}
    spec=json.loads(Path(protocol).read_text(encoding='utf-8'))
    for entry in spec['entries']:
        if entry['split'] not in records: continue
        for crop in entry['windows']:
            name=f'{entry["tile"]}_{crop[0]}_{crop[1]}'
            path=base_study/'cache'/(name+'.npz')
            if not path.is_file(): raise FileNotFoundError('Kaynak özellik önbelleği tamamlanmalı: '+str(path))
            records[entry['split']].append((name,path,'urban'))
    natural_ids=[]
    for split,natural in zip(('development','validation'),specs):
        for sample in natural['samples']:
            if sha256(sample['image']) != sample['image_sha256'] or sha256(sample['mask']) != sample['mask_sha256']:
                raise ValueError('Doğal veri dosyası değişmiş.')
            image=cv2.imdecode(np.fromfile(sample['image'],'uint8'),cv2.IMREAD_COLOR)
            label=cv2.imdecode(np.fromfile(sample['mask'],'uint8'),cv2.IMREAD_UNCHANGED)
            if label.shape != image.shape[:2] or min(label.shape)<512: raise ValueError('Doğal veri boyutu yetersiz.')
            for x in (0,448):
                name=sample['id']+f'_{x}'
                patch=image[:512,x:x+512]
                if patch.shape[:2] != (512,512): raise ValueError('Doğal pencere 512×512 olmalı.')
                features=encoder.features(patch,4)
                labels=label[:512,x:x+512][::4,::4].astype('int64')
                labels=np.where(labels==255,-1,labels)
                labels[:5]=labels[-5:]=-1; labels[:,:5]=labels[:,-5:]=-1
                path=cache/(name+'.npz')
                np.savez(path,features=features.astype('float16'),labels=labels)
                records[split].append((name,path,'natural'))
            natural_ids.append(sample['id'])
            print('Cached',split,sample['id'],flush=True)
    moments=[]; counts=np.zeros(2,'int64')
    for _,path,_ in records['development']:
        with np.load(path) as data:
            moments.append(data['features'][5:-5:8,5:-5:8].astype('float32').reshape(-1,419))
            labels=data['labels']; known=labels>=0
            counts += [np.sum(labels==0),np.sum(known & (labels!=0))]
    stats=np.concatenate(moments); mean=torch.tensor(stats.mean(0)).view(1,419,1,1)
    std=torch.tensor(np.maximum(stats.std(0),.02)).view(1,419,1,1)
    del stats,moments
    if (counts==0).any(): raise ValueError('Karışık eğitim iki sınıfı da içermeli.')
    head=make_head(2)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.001)
    weight=torch.tensor(1/np.sqrt(counts/counts.sum()),dtype=torch.float32); weight/=weight.mean()
    criterion=torch.nn.CrossEntropyLoss(weight=weight,ignore_index=-1)
    def tensors(path):
        with np.load(path) as data:
            value=torch.from_numpy(data['features'].astype('float32').transpose(2,0,1).copy()).unsqueeze(0)
            label=data['labels']; binary=np.where(label<0,-1,label!=0).astype('int64')
        return (value-mean)/std,torch.from_numpy(binary).unsqueeze(0)
    history=[]; best=None
    for epoch in range(1,epochs+1):
        head.train(); losses=[]
        for index in rng.permutation(len(records['development'])):
            x,y=tensors(records['development'][index][1])
            if not (y>=0).any(): continue
            if rng.random()<.5: x,y=x.flip(-1),y.flip(-1)
            if rng.random()<.5: x,y=x.flip(-2),y.flip(-2)
            optimizer.zero_grad(set_to_none=True); loss=criterion(head(x),y)
            loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        head.eval(); totals={t:{d:np.zeros(4,'int64') for d in ('urban','natural')} for t in plan['thresholds']}
        with torch.inference_mode():
            for _,path,domain in records['validation']:
                x,y=tensors(path); score=head(x).softmax(1)[0,0].numpy(); label=y[0].numpy()
                binary=np.where(label<0,-1,label==0)
                for threshold in totals: totals[threshold][domain]+=metric_counts(score,binary,threshold)
        rows=[{'model':DENSE_VERSION,'threshold':t,'domains':{d:f1_metrics(v) for d,v in values.items()},
               **f1_metrics(sum(values.values()))} for t,values in totals.items()]
        selected,passed=choose_domains(rows)
        macro=float(np.mean([d['f1'] for d in selected['domains'].values()]))
        rank=(passed,macro)
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'passes_gate':passed,'macro_f1':macro,
                        'selected':selected})
        print(json.dumps(history[-1]),flush=True)
        if best is None or rank>best:
            best=rank
            model=output/'surface_dense.pth'
            torch.save({'feature_version':DENSE_VERSION,'viewpoint':'aerial','num_classes':2,'encoder_sha256':encoder.sha256,
                        'head':head.state_dict(),'mean':mean,'std':std},model)
            selection={'selection_split':'validation','epoch':epoch,'threshold':selected['threshold'],'feature_grid_step':4,
                       'selected_model_path':str(model.resolve()),'model_sha256':sha256(model),
                       'encoder_path':str(Path(weights).resolve()),'encoder_sha256':encoder.sha256,
                       'feature_version':DENSE_VERSION,'protocol_sha256':sha256(protocol),'viewpoint':'aerial',
                       'passes_validation_gate':passed,'candidates':rows,'test_read_before_selection':False,
                       'validation_grid_step':4,'evaluation_border_px':20,'macro_f1':macro,
                       'development_manifest_sha256':sha256(development),'validation_manifest_sha256':sha256(validation)}
            (output/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
        (output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    training={'training_split':'development','natural_development_samples':specs[0]['samples'],
              'natural_validation_samples':specs[1]['samples'],'source_cache_plan_sha256':sha256(base_study/'plan.json'),
              'development_cache_sha256':{name:sha256(path) for name,path,_ in records['development']},
              'torch_version':str(torch.__version__),'plan_sha256':sha256(output/'plan.json')}
    (output/'training.json').write_text(json.dumps(training,indent=2),encoding='utf-8')
    return json.loads((output/'selection.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-study',type=Path,default=Path('outputs/dense_aerial_full'))
    parser.add_argument('--protocol',type=Path,default=Path('outputs/dense_expanded_protocol.json'))
    parser.add_argument('--development',type=Path,default=Path('data/datasets/agt_cv_split/development/manifest.json'))
    parser.add_argument('--validation',type=Path,default=Path('data/datasets/agt_cv_split/validation/manifest.json'))
    parser.add_argument('--encoder',type=Path,default=Path('models/resnet18-f37072fd.pth'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=24)
    args=parser.parse_args()
    study(args.base_study,args.protocol,args.development,args.validation,args.encoder,args.output_dir,args.epochs)
