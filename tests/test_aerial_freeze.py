"""Tam çözünürlük seçimi ve dış testin veri sızıntısı korumalarını doğrular."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from roversafe.potsdam_data import sha256


@unittest.skipUnless(importlib.util.find_spec('torch'),'İsteğe bağlı torch yok')
class AerialFreezeTests(unittest.TestCase):
    def test_full_resolution_selection_is_frozen_once_before_test(self):
        from scripts.freeze_aerial_selection import freeze
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); study=root/'study'; study.mkdir()
            image=np.zeros((96,96,3),'uint8'); image[:,:48]=255
            label=np.full((96,96),5,'uint8'); label[:,:48]=0
            image_path,mask_path=root/'image.png',root/'mask.png'
            cv2.imwrite(str(image_path),image); cv2.imwrite(str(mask_path),label)
            validation=root/'validation.json'
            validation.write_text(json.dumps({'split':'validation','samples':[{'id':'one','image':str(image_path),
                'mask':str(mask_path),'image_sha256':sha256(image_path),'mask_sha256':sha256(mask_path)}]}),encoding='utf-8')
            model=root/'model.pth'; model.write_bytes(b'fixture')
            protocol=root/'protocol.json'; protocol.write_text('{}')
            selection=study/'selection.json'
            selection.write_text(json.dumps({'selected_model_path':str(model),'model_sha256':sha256(model),
                'protocol_sha256':sha256(protocol),'validation_manifest_sha256':sha256(validation),
                'encoder_path':'encoder.pth','feature_version':'resnet18_dense_v4','threshold':.9}),encoding='utf-8')
            original=sha256(selection)
            fake=SimpleNamespace(predict=lambda image:SimpleNamespace(probability=image[:,:,0].astype('float32')/255))
            sample=('one',(0,0,96,96),image,(label==0).astype('int8'),label)
            with patch('scripts.freeze_aerial_selection.SurfacePredictor',return_value=fake),\
                    patch('scripts.freeze_aerial_selection.iter_patches',return_value=iter([sample])):
                result=freeze(study,protocol,validation)
            self.assertTrue(result['passes_validation_gate'])
            self.assertEqual(result['validation_grid_step'],1)
            self.assertEqual(sha256(study/'selection_grid4.json'),original)
            self.assertEqual(result['selection_source_sha256'],original)
            with self.assertRaises(ValueError): freeze(study,protocol,validation)

    def test_external_sequence_leak_is_rejected_before_loading_images(self):
        from scripts.evaluate_aerial_external import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); model=root/'model.pth'; model.write_bytes(b'fixture')
            (root/'selection.json').write_text(json.dumps({'validation_grid_step':1,
                'selected_model_path':str(model),'model_sha256':sha256(model)}),encoding='utf-8')
            seen={'scene_id':'same','original_image_sha256':'one'}
            (root/'training.json').write_text(json.dumps({'natural_development_samples':[seen],
                'natural_validation_samples':[]}),encoding='utf-8')
            path=root/'manifest.json'
            path.write_text(json.dumps({'split':'external_test','samples':[
                {'scene_id':'same','original_image_sha256':'different'}]}),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'kullanılmış'):
                evaluate(root,path,root/'result')
            self.assertFalse((root/'result').exists())
