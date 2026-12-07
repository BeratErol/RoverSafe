"""Dondurulmuş RUGD aynasından yeni, sekans bazlı doğal arazi stres testi hazırlar."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import ssl
import urllib.request

import numpy as np
from PIL import Image
import truststore

REPOSITORY = 'WilliamBonilla62/RUGD'
REVISION = 'ee289541664a8346a869ef81eeca93a76f557120'


def fetch(url):
    context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with urllib.request.urlopen(url,context=context,timeout=60) as response:
        return response.read()


def prepare(output, sequence_count=4, split_config=None, sequences=None, frames_per_sequence=2):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('RUGD örneği için yeni veya boş bir klasör seçin.')
    info = json.loads(fetch(f'https://huggingface.co/api/datasets/{REPOSITORY}/revision/{REVISION}'))
    files = {item['rfilename'] for item in info['siblings']}
    groups = defaultdict(list)
    for name in sorted(files):
        if name.startswith('RUGD_annotations/') and name.endswith('.png'):
            counterpart = name.replace('RUGD_annotations/','RUGD_frames-with-annotations/',1)
            if counterpart in files:
                groups[name.split('/')[1]].append((counterpart,name))
    if split_config is None and len(groups) < sequence_count:
        raise ValueError('İstenen sayıda eşleşen sekans bulunamadı.')
    selected = [(scene,'external_test',2) for scene in sorted(groups)[:sequence_count]]
    if sequences is not None:
        if split_config is not None or len(sequences) != len(set(sequences)) or not sequences:
            raise ValueError('Dış sekans listesi ayrık olmalı ve split-config ile birlikte verilmemeli.')
        if type(frames_per_sequence) is not int or frames_per_sequence < 1:
            raise ValueError('Sekans başına görüntü sayısı pozitif olmalı.')
        if any(scene not in groups for scene in sequences):
            raise ValueError('Bilinmeyen RUGD sekansı.')
        selected = [(scene,'external_test',frames_per_sequence) for scene in sequences]
    if split_config is not None:
        selected,seen = [],set()
        for split in ('development','validation','test'):
            count = split_config['frames_per_sequence'][split]
            if type(count) is not int or count < 1 or not split_config[split]:
                raise ValueError('Her bölüm için pozitif örnek sayısı ve sekans listesi gerekli.')
            for scene in split_config[split]:
                if scene in seen or scene not in groups or scene in split_config.get('excluded_seen_sequences',[]):
                    raise ValueError('Bölümler ayrık olmalı; görülmüş sekans yeni protokole alınamaz.')
                seen.add(scene)
                selected.append((scene,split,count))
    output.mkdir(parents=True,exist_ok=True)
    base = f'https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/'
    palette_text = fetch(base+'RUGD_annotation-colormap.txt').decode('utf-8-sig')
    palette = {}
    for line in palette_text.splitlines():
        values = line.split()
        if len(values) == 5 and values[0].isdigit():
            code,name,r,g,b = values
            palette[int(code)] = {'name':name.lower(),'rgb':[int(r),int(g),int(b)]}
    if not palette:
        raise ValueError('RUGD renk tablosu okunamadı.')
    target_names = {'dirt','gravel','asphalt','concrete'}
    unknown_names = {'void','sand','grass','mulch'}
    policy = {'target':[k for k,v in palette.items() if v['name'] in target_names],
              'unknown':[k for k,v in palette.items() if v['name'] in unknown_names]+[255]}
    policy['risk'] = [k for k in palette if k not in policy['target']+policy['unknown']]
    if not policy['target']:
        raise ValueError('Hedef sınıflar renk tablosuyla uyuşmuyor.')
    samples = []
    for scene,split,count in selected:
        pairs = groups[scene]
        indices = sorted(set(np.linspace(0,len(pairs)-1,count+2)[1:-1].round().astype(int))) if split_config or sequences else sorted({len(pairs)//3,2*len(pairs)//3})
        for index in indices:
            image_remote,mask_remote = pairs[index]
            stem = Path(image_remote).stem
            image_data,mask_data = fetch(base+image_remote),fetch(base+mask_remote)
            (output/'images').mkdir(exist_ok=True)
            (output/'masks').mkdir(exist_ok=True)
            image_path,mask_path = output/'images'/(stem+'.png'),output/'masks'/(stem+'.png')
            image_path.write_bytes(image_data)
            source_mask = output/(stem+'_source.png')
            source_mask.write_bytes(mask_data)
            with Image.open(source_mask) as mask:
                rgb = np.asarray(mask.convert('RGB'))
            labels = np.full(rgb.shape[:2],255,'uint8')
            for code,item in palette.items():
                labels[np.all(rgb == item['rgb'],axis=2)] = code
            Image.fromarray(labels).save(mask_path)
            samples.append({'id':stem,'scene_id':scene,'split':split,'image':str(image_path.resolve()),'mask':str(mask_path.resolve()),
                            'image_sha256':hashlib.sha256(image_data).hexdigest(),
                            'source_mask_sha256':hashlib.sha256(mask_data).hexdigest(),
                            'mask_sha256':hashlib.sha256(mask_path.read_bytes()).hexdigest()})
            print(stem,flush=True)
    manifest = {'dataset':'RUGD','official_source':'https://rugd.vision/','mirror':REPOSITORY,'revision':REVISION,
                'mirror_is_unofficial':True,'split':'development_validation_test' if split_config else 'external_test',
                'selection':split_config or ({'sequences':sequences,'frames_per_sequence':frames_per_sequence} if sequences else 'first sorted four sequences; frames at one-third and two-thirds of each sequence'),
                'viewpoint':'ground_robot_camera_not_drone_orthophoto','class_policy':policy,'palette':palette,
                'interpretation':'Independent natural-terrain semantic stress test; no metric geometry or physical rover safety labels.',
                'samples':samples}
    path = output/'manifest.json'
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('data/datasets/rugd_external'))
    parser.add_argument('--split-config',type=Path)
    parser.add_argument('--sequences',nargs='+')
    parser.add_argument('--frames-per-sequence',type=int,default=2)
    args = parser.parse_args()
    spec = json.loads(args.split_config.read_text(encoding='utf-8')) if args.split_config else None
    print(prepare(args.output_dir,split_config=spec,sequences=args.sequences,frames_per_sequence=args.frames_per_sequence))
