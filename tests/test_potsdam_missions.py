"""Sabit görev hazırlayıcısının çıktılardan uygun hedef seçmediğini doğrular."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scripts.prepare_potsdam_missions import prepare
from roversafe.potsdam_data import sha256
from roversafe.start_area_batch import load_protocol


class PotsdamMissionTests(unittest.TestCase):
    def test_preparation_preserves_fixed_exit_unknowns_and_frozen_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/'source'
            (source/'1_DSM').mkdir(parents=True)
            grid = from_origin(500000,4500000,.1,.1)
            rgb = np.full((3,40,40),150,'uint8')
            labels = np.zeros((3,40,40),'uint8')
            # Hiç pozitif etiket olmasa bile görev hazırlanır; uygun çıkış aranmaz.
            labels[2] = 255
            labels[:,4:8,4:8] = 0
            for name,array in (('top_potsdam_5_11_RGB.tif',rgb),('top_potsdam_5_11_label.tif',labels),
                               ('1_DSM/dsm_potsdam_05_11.tif',np.zeros((1,40,40),'float32'))):
                with rasterio.open(source/name,'w',driver='GTiff',width=40,height=40,count=len(array),
                                   dtype=array.dtype,crs='EPSG:32633',transform=grid) as dst:
                    dst.write(array)
            config = root/'missions.json'
            config.write_text(json.dumps({'tile':'5_11','missions':[{'id':'one','crop_xywh':[0,0,32,32],
                  'start_box_xywh':[2,2,10,20],'exit_pixel':[25,20]}]}),encoding='utf-8')
            model,selection,protocol = root/'model.joblib',root/'selection.json',root/'training.json'
            model.write_bytes(b'fixture not loaded for preparation')
            protocol.write_text('{}',encoding='utf-8')
            selection.write_text(json.dumps({'selection_split':'validation','threshold':.9,'feature_grid_step':4,
                  'model_sha256':sha256(model),'protocol_sha256':sha256(protocol)}),encoding='utf-8')
            path = prepare(source,root/'prepared',config,model,selection,protocol)
            _,cases = load_protocol(path)
            self.assertEqual(len(cases),2)
            predicted = json.loads(Path(cases[1]['manifest']).read_text(encoding='utf-8'))
            self.assertNotIn('ground_mask',predicted)
            self.assertEqual(predicted['mission']['exit_pixel'],[25,20])
            self.assertEqual(predicted['surface']['threshold'],.9)
            self.assertFalse(any('label' in name for name in predicted['source_sha256']))
            published=Path(__file__).resolve().parents[1]/'configs/rover_husky_a200.json'
            prepare(source,root/'husky',config,model,selection,protocol,rover_profile_path=published)
            husky=json.loads((root/'husky/one/predicted.json').read_text(encoding='utf-8'))
            self.assertEqual(husky['rover']['width_m'],.67)
            self.assertIn('manufacturer_published',husky['rover_profile_provenance'])
            self.assertEqual(husky['mission']['exit_pixel'],[25,20])
            with rasterio.open(root/'prepared/one/reference_mask.tif') as src:
                mask = src.read(1,masked=True)
                self.assertEqual(int(mask.mask.sum()),16)
                self.assertEqual(int(mask.compressed().sum()),0)
