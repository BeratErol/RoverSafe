"""Büyük veri ve yerel çıktılar olmadan izlenebilir kaynak kod ZIP paketi hazırlar."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def build(destination):
    destination = Path(destination).resolve()
    if destination.suffix.lower() != '.zip' or destination.exists():
        raise ValueError('Yeni bir .zip dosyası seçin; mevcut paket üzerine yazılmaz.')
    # .gitignore politikası geçerlidir; henüz commit edilmemiş yeni kod da pakete girer.
    listing = subprocess.run(['git','ls-files','--cached','--others','--exclude-standard','-z'],
                              cwd=ROOT,check=True,capture_output=True).stdout
    names = sorted(set(name.decode('utf-8') for name in listing.split(b'\0') if name))
    records = []
    for name in names:
        source = ROOT/name
        if source.resolve() == destination:
            continue
        if not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(ROOT):
            raise ValueError(f'Paket kaynağı normal proje dosyası olmalı: {name}')
        data = source.read_bytes()
        records.append({'path':name,'size_bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    commit = subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,check=True,capture_output=True,text=True).stdout.strip()
    status = subprocess.run(['git','status','--porcelain'],cwd=ROOT,check=True,capture_output=True,text=True).stdout
    manifest = {'kind':'roversafe_source_snapshot','base_commit':commit,'working_tree_dirty':bool(status.strip()),
                'files':records,'note':'Source snapshot; dependencies, datasets and model binaries are installed separately.'}
    destination.parent.mkdir(parents=True,exist_ok=True)
    try:
        with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED) as archive:
            for item in records:
                data = (ROOT/item['path']).read_bytes()
                if hashlib.sha256(data).hexdigest() != item['sha256']:
                    raise ValueError(f'Paketlenirken kaynak değişti: {item["path"]}')
                archive.writestr('RoverSafe/'+item['path'],data)
            archive.writestr('RoverSafe/RELEASE_MANIFEST.json',json.dumps(manifest,indent=2))
        with zipfile.ZipFile(destination) as archive:
            if archive.testzip() is not None:
                raise ValueError('ZIP bütünlük kontrolü başarısız.')
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/RoverSafe-source.zip'))
    args = parser.parse_args()
    try:
        result = build(args.output)
    except (OSError,ValueError,subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f'{len(result["files"])} files: {args.output}')
