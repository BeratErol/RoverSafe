"""Tek komutla internetsiz görev demosu, rota karşılaştırması ve kabul raporu üretir."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import rasterio
from scripts.create_start_area_sample import prepare
from scripts.verify_start_area import verify
from roversafe.start_area_batch import run_batch
from roversafe.rover_profile import RoverProfile


def run_demo(output, rover_profile_path=None):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Demo için yeni veya boş bir klasör seçin.')
    output.mkdir(parents=True,exist_ok=True)
    # İzin sınırları içindeki pürüzlü yama; en kısa yol ile arazi maliyeti ayrışır.
    published = json.loads(Path(rover_profile_path).read_text(encoding='utf-8')) if rover_profile_path else None
    profile = RoverProfile(**published['profile']) if published else RoverProfile()
    manifest = prepare(output/'inputs','fixed_valid',profile=profile,resolution_m=.05 if published else .1)
    with rasterio.open(manifest.parent/'elevation.tif','r+') as dst:
        height = dst.read()
        amplitude = min(.025,profile.max_roughness_m*.7,profile.max_step_m*.3) if published else .025
        stripe = np.where(np.arange(30)%2 == 0,amplitude,-amplitude)
        height[0,40:80,65:95] = stripe
        dst.write(height)
    spec = json.loads(manifest.read_text(encoding='utf-8'))
    if published:
        spec['rover_profile_provenance'] = published['provenance']
    cases = []
    for mode in ('shortest','terrain_cost'):
        variant = dict(spec,routing={'mode':mode,'terrain_weight':8,'clearance_weight':0})
        (manifest.parent/(mode+'.json')).write_text(json.dumps(variant,indent=2),encoding='utf-8')
        cases.append({'id':mode,'mission_id':'rough_patch','method':mode,
                      'manifest':f'inputs/{mode}.json','reference_mask':'inputs/ground_mask.tif'})
    protocol = output/'routing_study.json'
    protocol.write_text(json.dumps({'description':'Synthetic rough-patch demo; illustrative weights; not real terrain validation.',
                                    'cases':cases},indent=2),encoding='utf-8')
    summary = run_batch(protocol,output/'routing')
    acceptance = verify(output/'acceptance',profile=profile,resolution_m=.05 if published else .1)
    passed = summary['completed'] and acceptance['passed']
    reports = {row['method']:row['route_metrics'] for row in summary['results']}
    comparison = {'shortest':reports['shortest'],'terrain_cost':reports['terrain_cost'],
                  'lower_weighted_cost':reports['terrain_cost']['route_cost_m_equivalent'] < reports['shortest']['route_cost_m_equivalent']}
    passed &= comparison['lower_weighted_cost']
    result = {'completed':bool(passed),'synthetic_cases':acceptance['case_count'],
              'rover_profile_provenance':published['provenance'] if published else None,
              'routing_comparison':comparison,'interpretation':'Software demo with generated reference ground; no perception or field safety validation.'}
    (output/'demo_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/complete_demo'))
    parser.add_argument('--rover-profile',type=Path,help='profile ve provenance bölümlü yayımlanmış referans profili')
    args = parser.parse_args()
    try:
        result = run_demo(args.output_dir,args.rover_profile)
    except (OSError,ValueError,KeyError,TypeError) as error:
        parser.error(str(error))
    print(args.output_dir/'routing/report.html')
    raise SystemExit(0 if result['completed'] else 1)
