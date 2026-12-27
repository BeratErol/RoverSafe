"""AGT-CV COCO çokgenlerini görünür zemin için muhafazakâr etiketlere dönüştürür."""

import cv2
import numpy as np

TARGET = {'trail','gravel','concrete','asphalt'}
UNKNOWN = {'sky'}


def decode_annotation(spec):
    if len(spec.get('images',[])) != 1:
        raise ValueError('Kare başına tek görüntülü COCO kaydı gerekli.')
    image=spec['images'][0]
    height,width=image['height'],image['width']
    if type(height) is not int or type(width) is not int or min(height,width)<1:
        raise ValueError('COCO boyutları pozitif tam sayı olmalı.')
    names={entry['id']:entry['name'].lower() for entry in spec['categories']}
    target,risk=np.zeros((height,width),'uint8'),np.zeros((height,width),'uint8')
    classes=np.full((height,width),-1,'int8')
    for annotation in spec['annotations']:
        if annotation['image_id'] != image['id'] or annotation['category_id'] not in names:
            raise ValueError('COCO görüntü veya kategori kimliği uyuşmuyor.')
        name=names[annotation['category_id']]
        if name in UNKNOWN: continue
        segments=annotation['segmentation']
        if not isinstance(segments,list): raise ValueError('Bu okuyucu COCO çokgenleri gerektirir; RLE sessizce atlanmaz.')
        mask=np.zeros((height,width),'uint8')
        for segment in segments:
            points=np.asarray(segment,dtype='float64')
            if points.ndim != 1 or len(points)<6 or len(points)%2 or not np.isfinite(points).all():
                raise ValueError('Geçersiz COCO çokgeni.')
            points=points.reshape(-1,2)
            if (points<0).any() or (points[:,0]>width).any() or (points[:,1]>height).any():
                raise ValueError('COCO çokgeni görüntü sınırları dışında.')
            cv2.fillPoly(mask,[np.rint(points).astype('int32')],1)
        if name in TARGET:
            target |= mask
            classes[mask.astype(bool)]=0
        else:
            risk |= mask
    # Üst üste gelen engel etiketi zemin etiketinin üstündedir; boşluk bilinmeyendir.
    classes[risk.astype(bool)]=5
    return classes
