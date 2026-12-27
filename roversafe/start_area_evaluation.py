"""Başlangıç önerisini bilinen/bilinmeyen semantik etiketlere karşı ölçer."""

import numpy as np
import cv2
import rasterio
from rasterio.transform import Affine


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def read_reference(path, report):
    """Referansı yalnız tahmin sonrası okur; nodata etiketleri bilinmeyen kalır."""
    with rasterio.open(path) as src:
        expected = Affine.from_gdal(*report['transform_gdal'])
        if (src.count != 1 or src.shape != tuple(report['shape_rows_columns'])
                or src.crs != rasterio.crs.CRS.from_string(report['crs']) or src.transform != expected):
            raise ValueError('Değerlendirme maskesi analizle aynı CRS, ızgara ve boyutta olmalı.')
        values = src.read(1, masked=True)
        if not np.isin(values.compressed(), [0, 1]).all():
            raise ValueError('Değerlendirme etiketi 0 veya 1 olmalı; bilinmeyenler nodata olarak tanımlanmalı.')
        known = ~np.ma.getmaskarray(values)
        return values.filled(0) == 1, known


def evaluate(report, ground, reference, known):
    """Öneri yoksa ayak izi/rota ölçümleri boş kalır; çekimserlik başarı sayılmaz."""
    shape = tuple(report['shape_rows_columns'])
    for value in (ground, reference, known):
        if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype != bool:
            raise ValueError('Tahmin ve etiketler aynı ızgarada bool diziler olmalı.')
    target, non_target = reference & known, ~reference & known
    tp = int((ground & target).sum())
    fp = int((ground & non_target).sum())
    fn = int((~ground & target).sum())
    metrics = {'tp': tp, 'fp': fp, 'fn': fn, 'known_pixels': int(known.sum()),
               'unknown_pixels': int((~known).sum()), 'precision': ratio(tp, tp+fp),
               'recall': ratio(tp, tp+fn), 'iou': ratio(tp, tp+fp+fn),
               'proposal': report['best'] is not None,
               'footprint_non_target_fraction': None, 'footprint_unknown_fraction': None,
               'route_non_target_fraction': None, 'route_unknown_fraction': None,
               'route_envelope_outside_raster': None}
    if report['best'] is None:
        return metrics
    x, y, width, height = report['best']['footprint_with_margin_px']
    if min(x, y) < 0 or min(width, height) < 1 or x+width > shape[1] or y+height > shape[0]:
        raise ValueError('Önerilen ayak izi referans haritanın dışında.')
    metrics['footprint_non_target_fraction'] = float(non_target[y:y+height,x:x+width].mean())
    metrics['footprint_unknown_fraction'] = float((~known)[y:y+height,x:x+width].mean())
    route = np.asarray(report['route_pixels'])
    if (route.ndim != 2 or route.shape[1] != 2 or route.dtype.kind not in 'iu'
            or (route < 0).any() or (route[:,0] >= shape[1]).any() or (route[:,1] >= shape[0]).any()):
        raise ValueError('Rota koordinatları referans haritanın içinde tam sayılar olmalı.')
    if (list(route[0]) != report['best']['center_pixel']
            or list(route[-1]) != list(report['mission']['exit_pixel'])
            or (len(route) > 1 and not (np.abs(np.diff(route,axis=0)).sum(axis=1) == 1).all())):
        raise ValueError('Rota uçları veya dört komşulu bağlantıları geçersiz.')
    dx, dy = report['resolution_m']
    rover = report['rover']
    radius = np.hypot(rover['width_m'],rover['length_m'])/2 + rover['margin_m']
    # Hücre köşesindeki olası örtüşmeyi de dahil eden muhafazakâr semantik zarf.
    envelope = radius + np.hypot(dx,dy)/2
    rx, ry = int(np.ceil(envelope/dx)), int(np.ceil(envelope/dy))
    yy, xx = np.mgrid[-ry:ry+1,-rx:rx+1]
    kernel = (np.hypot(xx*dx,yy*dy) <= envelope).astype('uint8')
    centers = np.zeros(shape, 'uint8')
    centers[route[:,1], route[:,0]] = 1
    swept = cv2.dilate(centers, kernel).astype(bool)
    metrics['route_non_target_fraction'] = float(non_target[swept].mean())
    metrics['route_unknown_fraction'] = float((~known)[swept].mean())
    border_clearance = min(float(((route[:,0]+.5)*dx).min()),
                           float(((shape[1]-route[:,0]-.5)*dx).min()),
                           float(((route[:,1]+.5)*dy).min()),
                           float(((shape[0]-route[:,1]-.5)*dy).min()))
    metrics['route_envelope_outside_raster'] = bool(border_clearance < radius)
    return metrics


def aggregate(rows):
    completed = [row for row in rows if row['status'] != 'analysis_failed']
    measured = [row['metrics'] for row in rows if row.get('metrics') is not None]
    tp, fp, fn = (sum(item[key] for item in measured) for key in ('tp','fp','fn'))
    proposals = [row for row in completed if row.get('proposal')]
    measured_proposals = [item for item in measured if item['proposal']]
    return {'case_count': len(rows), 'completed_count': len(completed),
            'analysis_failure_count': len(rows)-len(completed),
            'evaluation_failure_count': sum(row.get('evaluation_error') is not None for row in rows),
            'proposal_count': len(proposals), 'proposal_rate_completed': ratio(len(proposals),len(completed)),
            'evaluated_count': len(measured), 'tp': tp, 'fp': fp, 'fn': fn,
            'precision': ratio(tp,tp+fp), 'recall': ratio(tp,tp+fn), 'iou': ratio(tp,tp+fp+fn),
            'evaluated_proposal_count': len(measured_proposals),
            'footprint_non_target_rate': ratio(sum(m['footprint_non_target_fraction'] > 0 for m in measured_proposals),len(measured_proposals)),
            'footprint_unknown_rate': ratio(sum(m['footprint_unknown_fraction'] > 0 for m in measured_proposals),len(measured_proposals)),
            'route_non_target_rate': ratio(sum(m['route_non_target_fraction'] > 0 for m in measured_proposals),len(measured_proposals)),
            'route_unknown_rate': ratio(sum(m['route_unknown_fraction'] > 0 for m in measured_proposals),len(measured_proposals)),
            'route_outside_raster_rate': ratio(sum(m['route_envelope_outside_raster'] for m in measured_proposals),len(measured_proposals))}
