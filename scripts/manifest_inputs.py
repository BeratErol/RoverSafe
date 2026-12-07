"""Görev varyantlarını taşırken dosya girdilerini aynı kaynaklara bağlar."""

from copy import deepcopy


def absolute_inputs(spec,base):
    result=deepcopy(spec)
    for key in ('rgb','elevation','ground_mask','allowed_mask','start_zone'):
        if key in result: result[key]=str((base/result[key]).resolve())
    for section,keys in (('surface',('model_path','encoder_path')),('obstacles',('model_path',)),
                         ('elevation_quality',('validity_mask','error_bound_raster'))):
        for key in keys:
            if result.get(section,{}).get(key): result[section][key]=str((base/result[section][key]).resolve())
    return result
