"""Önceden tanımlı görevleri Potsdam'a aktarır; çıkışlar uygunluk sonucundan seçilmez."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import rasterio
from rasterio.windows import Window
from roversafe.potsdam_data import decode_labels, sha256, tile_names
from roversafe.rover_profile import RoverProfile
from scripts.create_native_start_manifest import create


def _box(box, width, height):
    if (not isinstance(box,list) or len(box) != 4 or any(type(v) is not int for v in box)
            or min(box[:2]) < 0 or min(box[2:]) < 1
            or box[0]+box[2] > width or box[1]+box[3] > height):
        raise ValueError('Kırpma ve başlangıç kutuları rasterın içinde pozitif boyutlu tam sayılar olmalı.')
    return box


def prepare(source, destination, mission_config, model, selection, training_protocol, yolo_model=None, *, rover_profile_path=None):
    source, destination = Path(source), Path(destination)
    config = json.loads(Path(mission_config).read_text(encoding='utf-8-sig'))
    published = json.loads(Path(rover_profile_path).read_text(encoding='utf-8')) if rover_profile_path else None
    profile = RoverProfile(**published['profile']) if published else RoverProfile()
    rgb_name,label_name,dsm_name = tile_names(config['tile'])
    paths = {'rgb':source/rgb_name,'labels':source/label_name,'elevation':source/'1_DSM'/(dsm_name+'.tif')}
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Görev hazırlamak için yeni veya boş bir klasör seçin.')
    if not isinstance(config.get('missions'),list) or not config['missions']:
        raise ValueError('En az bir görev tanımı gerekli.')
    ids = set()
    hashes = {str(path.resolve()):sha256(path) for path in paths.values()}
    cases = []
    with rasterio.open(paths['rgb']) as rgb, rasterio.open(paths['labels']) as labels, rasterio.open(paths['elevation']) as elevation:
        if rgb.count != 3 or rgb.dtypes != ('uint8',)*3 or labels.count != 3 or labels.dtypes != ('uint8',)*3:
            raise ValueError('Potsdam RGB ve etiketler üç uint8 bantlı olmalı.')
        if (elevation.count != 1 or elevation.shape != rgb.shape or elevation.crs != rgb.crs
                or elevation.transform != rgb.transform or labels.shape != rgb.shape
                or (labels.crs is not None and (labels.crs != rgb.crs or labels.transform != rgb.transform))):
            raise ValueError('Potsdam kaynakları aynı karo ızgarasını paylaşmalı.')
        if (rgb.crs is None or not rgb.crs.is_projected or rgb.crs.linear_units != 'metre'
                or rgb.transform.b or rgb.transform.d or rgb.transform.a <= 0 or rgb.transform.e >= 0
                or elevation.scales != (1.0,) or elevation.offsets != (0.0,)):
            raise ValueError('Döndürülmemiş metre tabanlı ızgara ve fiziksel DSM değerleri gerekli.')
        for mission in config['missions']:
            name = mission['id']
            if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,49}',name) or name in ids:
                raise ValueError('Görev kimlikleri geçerli ve benzersiz olmalı.')
            ids.add(name)
            crop = _box(mission['crop_xywh'],rgb.width,rgb.height)
            width,height = crop[2:]
            _box(mission['start_box_xywh'],width,height)
            goal = mission['exit_pixel']
            if (not isinstance(goal,list) or len(goal) != 2 or any(type(v) is not int or v < 0 for v in goal)
                    or goal[0] >= width or goal[1] >= height):
                raise ValueError('Çıkış noktası kırpmanın içinde olmalı.')
        destination.mkdir(parents=True,exist_ok=True)
        for mission in config['missions']:
            name = mission['id']
            crop = mission['crop_xywh']
            width,height = crop[2:]
            folder = destination/name
            folder.mkdir()
            window = Window(*crop)
            grid = rgb.window_transform(window)
            image = rgb.read(window=window)
            rgb_valid = np.all(rgb.read_masks(window=window) > 0,axis=0)
            binary,_ = decode_labels(labels.read(window=window).transpose(1,2,0))
            label_valid = np.all(labels.read_masks(window=window) > 0,axis=0)
            binary[~rgb_valid | ~label_valid] = -1
            target = np.where(binary < 0,255,binary.astype('int16')).astype('uint8')
            zone = np.zeros((height,width),'uint8')
            x,y,w,h = mission['start_box_xywh']
            zone[y:y+h,x:x+w] = 1
            arrays = {'rgb':image,'elevation':elevation.read(window=window,masked=True).astype('float32').filled(np.nan),
                      'reference_mask':target[None], 'allowed_mask':np.ones((1,height,width),'uint8'), 'start_zone':zone[None]}
            for key,array in arrays.items():
                with rasterio.open(folder/(key+'.tif'),'w',driver='GTiff',width=width,height=height,
                                   count=len(array),dtype=array.dtype,transform=grid,crs=rgb.crs,
                                   nodata=255 if key == 'reference_mask' else None,compress='deflate') as dst:
                    dst.write(array)
                    if key == 'rgb':
                        dst.write_mask(rgb_valid.astype('uint8')*255)
            spec = {key:key+'.tif' for key in ('rgb','elevation','allowed_mask','start_zone')}
            spec.update(ground_mode='reference',ground_mask='reference_mask.tif',elevation_unit='m',elevation_kind='DSM',
                        dataset_source=f'ISPRS Potsdam {config["tile"]}, BSF Swissphoto; urban semantic proxy.',
                        ground_mask_source='Official impervious-surface labels; unknown/nodata excluded.',
                        mission_source='Fixed illustrative zone/exit from mission config, not derived from terrain eligibility.',
                        source_sha256=hashes,crop_xywh=crop,rover=asdict(profile),
                        mission={'mode':'select_within_zone','exit_pixel':mission['exit_pixel'],
                                 'rule_context':'fixed_research_mission_not_competition_authorization'})
            if published:
                spec['rover_profile_provenance'] = published['provenance']
            reference = folder/'reference.json'
            reference.write_text(json.dumps(spec,indent=2),encoding='utf-8')
            predicted = folder/'predicted.json'
            create(reference,predicted,Path(model),Path(selection),Path(training_protocol))
            methods = ['reference','predicted']
            if yolo_model is not None:
                create(reference,folder/'predicted_yolo.json',Path(model),Path(selection),Path(training_protocol),Path(yolo_model))
                methods.append('predicted_yolo')
            for method in methods:
                cases.append({'id':name+'_'+method,'mission_id':name,'method':method,
                              'manifest':f'{name}/{method}.json','reference_mask':f'{name}/reference_mask.tif'})
    protocol = {'description':config.get('description','Fixed Potsdam missions'), 'tile':config['tile'],
                'mission_config_sha256':sha256(mission_config),'source_sha256':hashes,
                'selection_sha256':sha256(selection),'reference_role':'impervious-surface semantic proxy; not physical safety',
                'cases':cases}
    path = destination/'study.json'
    path.write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,default=Path('data/datasets/potsdam'))
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/potsdam_missions_inputs'))
    parser.add_argument('--missions',type=Path,default=Path('configs/potsdam_missions.json'))
    parser.add_argument('--model',type=Path,default=Path('models/surface_potsdam.joblib'))
    parser.add_argument('--selection',type=Path,default=Path('outputs/potsdam_native_study/selection.json'))
    parser.add_argument('--training-protocol',type=Path,default=Path('outputs/potsdam_native_study/protocol.json'))
    parser.add_argument('--yolo-model',type=Path)
    parser.add_argument('--rover-profile',type=Path)
    args = parser.parse_args()
    try:
        print(prepare(args.source_dir,args.output_dir,args.missions,args.model,args.selection,args.training_protocol,args.yolo_model,
                      rover_profile_path=args.rover_profile))
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.error(str(error))
