"""Önceden incelenmiş dış veriyi açıkça geliştirmeye ayırır; özgün kaydı korur."""

import argparse
import json
from pathlib import Path


def repurpose(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists() or source.resolve() == destination.resolve():
        raise ValueError('Yeni bir çıktı manifesti seçin; özgün kayıt değiştirilmez.')
    spec = json.loads(source.read_text(encoding='utf-8'))
    if not spec.get('samples'):
        raise ValueError('Örnekler boş olamaz.')
    spec['retired_external_for_development'] = True
    spec['evaluation_note'] = (
        'Former external evaluation set explicitly repurposed as development. '
        'Scores on this set are not independent tests for models trained with it.')
    for sample in spec['samples']:
        sample['prior_split'] = sample['split']
        sample['split'] = 'development'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(spec, indent=2), encoding='utf-8')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(repurpose(args.source, args.output))
