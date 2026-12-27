"""Toplu çalışmada hata saklama, eşleşen görev ve bilinmeyen etiket davranışları."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import from_origin
from scripts.create_start_area_sample import prepare
from roversafe.start_area_batch import load_protocol, run_batch
from roversafe.start_area_evaluation import aggregate, evaluate, read_reference
from roversafe.start_area_cli import run
from roversafe.batch_report import write_html


class StartBatchTests(unittest.TestCase):
    def test_html_escapes_protocol_and_error_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = {'protocol':{'description':'<script>alert(1)</script>'},'methods':{},
                       'results':[{'id':'broken','status':'analysis_failed','metrics':None,
                                   'error':'<img src=x onerror=alert(2)>','evaluation_error':None}]}
            write_html(summary,root)
            page = (root/'report.html').read_text(encoding='utf-8')
            self.assertNotIn('<script>',page)
            self.assertNotIn('<img src=x',page)
            self.assertIn('&lt;script&gt;',page)

    def protocol(self, root, cases):
        path = root/'study.json'
        path.write_text(json.dumps({'cases':cases}),encoding='utf-8')
        return path

    def case(self, manifest, **kwargs):
        return {'id':'flat_reference','mission_id':'flat','method':'reference','manifest':str(manifest),
                'reference_mask':str(manifest.parent/'ground_mask.tif'),**kwargs}

    def test_batch_preserves_missing_cases_and_proposal_denominators(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = prepare(root/'inputs','fixed_valid')
            cases = [self.case(manifest),self.case(root/'missing.json',id='missing',mission_id='missing')]
            summary = run_batch(self.protocol(root,cases),root/'out')
            self.assertFalse(summary['completed'])
            self.assertEqual(summary['methods']['reference']['case_count'],2)
            self.assertEqual(summary['methods']['reference']['completed_count'],1)
            self.assertEqual(summary['methods']['reference']['analysis_failure_count'],1)
            self.assertEqual(summary['methods']['reference']['proposal_rate_completed'],1)
            self.assertTrue((root/'out/summary.csv').is_file())
            self.assertTrue((root/'out/report.html').is_file())
            self.assertIsNotNone(summary['results'][1]['error'])

    def test_evaluation_grid_mismatch_is_a_visible_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = prepare(root/'inputs')
            target = root/'reference.tif'
            with rasterio.open(target,'w',driver='GTiff',width=160,height=120,count=1,dtype='uint8',
                               crs='EPSG:32633',transform=from_origin(500001,4500000,.1,.1)) as dst:
                dst.write(np.ones((1,120,160),'uint8'))
            summary = run_batch(self.protocol(root,[self.case(manifest,reference_mask=str(target))]),root/'out')
            self.assertFalse(summary['completed'])
            self.assertEqual(summary['methods']['reference']['evaluation_failure_count'],1)
            self.assertIsNone(summary['results'][0]['metrics'])
            self.assertTrue(summary['results'][0]['proposal'])

    def test_protocol_rejects_mismatched_missions_and_path_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = prepare(root/'inputs')
            variant = json.loads(manifest.read_text(encoding='utf-8'))
            variant['mission']['exit_pixel'] = [129,60]
            other = manifest.parent/'other.json'
            other.write_text(json.dumps(variant),encoding='utf-8')
            cases = [self.case(manifest),self.case(other,id='other',method='variant')]
            with self.assertRaisesRegex(ValueError,'eşleşmeli'):
                load_protocol(self.protocol(root,cases))
            for case in (self.case(manifest,id='../escape'),self.case(manifest,reference_mask='')):
                with self.assertRaises(ValueError):
                    load_protocol(self.protocol(root,[case]))
            future_output = root/'new_output'
            case = self.case(manifest,reference_mask=str(future_output/'flat_reference/decision.tif'))
            with self.assertRaisesRegex(ValueError,'dışında olmalı'):
                run_batch(self.protocol(root,[case]),future_output)
            self.assertFalse(future_output.exists())

    def test_evaluation_is_read_after_analysis_and_abstention_is_not_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = prepare(root/'inputs','wall')
            events = []
            def analyze(*args):
                events.append('inference')
                return run(*args)
            def reference(*args):
                events.append('evaluation')
                return read_reference(*args)
            with patch('roversafe.start_area_batch.run',side_effect=analyze),patch('roversafe.start_area_batch.read_reference',side_effect=reference):
                summary = run_batch(self.protocol(root,[self.case(manifest)]),root/'out')
            self.assertEqual(events,['inference','evaluation'])
            metrics = summary['results'][0]['metrics']
            self.assertFalse(metrics['proposal'])
            self.assertIsNone(metrics['footprint_non_target_fraction'])
            self.assertIsNone(summary['methods']['reference']['footprint_non_target_rate'])

    def test_unknown_labels_are_separate_from_known_non_target(self):
        report = {'shape_rows_columns':[12,16],'resolution_m':[.1,.2],
                  'mission':{'exit_pixel':[9,6]},'rover':{'width_m':.1,'length_m':.1,'margin_m':0},
                  'best':{'center_pixel':[5,6],'footprint_with_margin_px':[4,5,3,3]},
                  'route_pixels':[[x,6] for x in range(5,10)]}
        reference = np.ones((12,16),bool)
        reference[:,8:] = False
        known = np.ones_like(reference)
        known[5:8,4:7] = False
        metrics = evaluate(report,np.ones_like(reference),reference,known)
        self.assertEqual(metrics['fp'],12*8)
        self.assertEqual(metrics['unknown_pixels'],9)
        self.assertEqual(metrics['footprint_unknown_fraction'],1)
        self.assertEqual(metrics['footprint_non_target_fraction'],0)
        self.assertGreater(metrics['route_unknown_fraction'],0)
        self.assertGreater(metrics['route_non_target_fraction'],0)
        self.assertFalse(metrics['route_envelope_outside_raster'])
        report['best'] = None
        empty = evaluate(report,np.zeros_like(reference),reference,known)
        rows = [{'status':'no_reachable_candidate','proposal':False,'metrics':empty}]
        self.assertIsNone(aggregate(rows)['precision'])
        self.assertEqual(aggregate(rows)['recall'],0)

    def test_reference_nodata_is_not_counted_as_negative(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = prepare(root/'inputs','fixed_valid')
            reference = manifest.parent/'ground_mask.tif'
            with rasterio.open(reference,'r+') as dst:
                array = dst.read(); array[:,0:5,:] = 255; dst.write(array); dst.nodata = 255
            report = run(manifest,root/'out')
            target, known = read_reference(reference,report)
            self.assertEqual(int((~known).sum()),800)
            self.assertFalse(target[:5].any())

    def test_paired_reference_proposal_and_model_abstention(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = prepare(root/'inputs','fixed_valid')
            raw = json.loads(manifest.read_text(encoding='utf-8'))
            raw.pop('ground_mask')
            raw.update(ground_mode='predicted',surface={'model_path':'model.joblib','threshold':.6})
            predicted = manifest.parent/'predicted.json'
            predicted.write_text(json.dumps(raw),encoding='utf-8')
            (manifest.parent/'model.joblib').write_bytes(b'fixture')
            predictor = SimpleNamespace(model_sha256='fixture',predict=lambda image:
                SimpleNamespace(probability=np.zeros(image.shape[:2],np.float32)))
            cases = [self.case(manifest),self.case(predicted,id='zero_model',method='zero_model')]
            with patch('roversafe.start_area_perception.SurfacePredictor',return_value=predictor):
                summary = run_batch(self.protocol(root,cases),root/'out')
            self.assertTrue(summary['completed'])
            self.assertTrue(summary['pairs'][0]['missed_reference_proposal'])
            self.assertEqual(summary['paired_methods']['zero_model']['missed_reference_proposal'],1)


if __name__ == '__main__':
    unittest.main()
