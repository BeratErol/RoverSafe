"""Doğal hava etiketleri ve iki alanlı model kabul koşullarını doğrular."""

import importlib.util
import unittest
from roversafe.agt_cv_data import decode_annotation
import numpy as np


class AerialDataTests(unittest.TestCase):
    def test_overlapping_risk_wins_and_unannotated_stays_unknown(self):
        spec={'images':[{'id':1,'width':16,'height':16}],
              'categories':[{'id':1,'name':'trail'},{'id':2,'name':'rock'}],
              'annotations':[{'image_id':1,'category_id':2,'segmentation':[[4,4,8,4,8,8,4,8]]},
                             {'image_id':1,'category_id':1,'segmentation':[[0,0,10,0,10,10,0,10]]}]}
        labels=decode_annotation(spec)
        self.assertEqual(labels[6,6],5)
        self.assertEqual(labels[1,1],0)
        self.assertEqual(labels[15,15],-1)
        spec['annotations'].reverse()
        np.testing.assert_array_equal(decode_annotation(spec),labels)

    def test_unhandled_coco_encoding_does_not_silently_drop_obstacles(self):
        spec={'images':[{'id':1,'width':16,'height':16}],'categories':[{'id':1,'name':'rock'}],
              'annotations':[{'image_id':1,'category_id':1,'segmentation':{'counts':'encoded'}}]}
        with self.assertRaisesRegex(ValueError,'RLE'):
            decode_annotation(spec)

    @unittest.skipUnless(importlib.util.find_spec('torch'),'İsteğe bağlı torch yok')
    def test_pooled_success_cannot_hide_natural_domain_failure(self):
        from scripts.train_dense_mixed import choose_domains
        good={'precision':.9,'recall':.6,'f1':.72}
        bad={'precision':.4,'recall':.8,'f1':.53}
        rows=[{'threshold':.5,'domains':{'urban':good,'natural':bad}}]
        _,passed=choose_domains(rows)
        self.assertFalse(passed)
        rows.append({'threshold':.7,'domains':{'urban':good,'natural':good}})
        selected,passed=choose_domains(rows)
        self.assertTrue(passed)
        self.assertEqual(selected['threshold'],.7)
