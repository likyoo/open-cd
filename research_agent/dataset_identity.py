"""Verify generated datasets against source-evidenced real split directories/manifests."""

import json
from pathlib import Path

IMAGE_SUFFIXES={'.png','.jpg','.jpeg','.tif','.tiff','.bmp','.npy','.npz','.jp2','.webp'}


def expected_samples(root: Path, spec: dict) -> tuple[Path,set[str]]:
    sample_root=(root/spec['sample_root']).resolve(strict=True)
    if not sample_root.is_relative_to(root):raise ValueError('Split sample root escapes configured data')
    if spec.get('manifest'):
        path=(root/spec['manifest']).resolve(strict=True)
        if not path.is_relative_to(root) or path.stat().st_size>32*1024**2:raise ValueError('Invalid/oversized split manifest')
        if path.suffix.lower()=='.json':
            rows=json.loads(path.read_text(encoding='utf-8'))
            for key in spec.get('items_path',[]):rows=rows[key]
            rows=[r[spec['id_field']] for r in rows] if spec.get('id_field') else rows
        else:
            rows=[line.strip().split()[0] for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        if not isinstance(rows,list) or any(not isinstance(r,str) for r in rows):raise ValueError('Split manifest must resolve to explicit sample identifiers')
        keys=set(rows)
        if len(keys)!=len(rows):raise ValueError('Duplicate sample in split manifest')
    else:
        keys={p.relative_to(sample_root).as_posix() for p in sample_root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
    if not keys:raise ValueError('Empty independently enumerated split')
    return sample_root,keys


def verify_dataset_rows(root: Path, datasets: dict, specs: dict, sources: dict) -> dict:
    root=root.resolve(strict=True)
    consumed={}
    physical={}
    for split, dataset in datasets.items():
        spec=specs.get(split,{})
        ref=spec.get('evidence',{})
        if not isinstance(ref.get('quote'),str) or len(ref['quote'].strip())<12 or ref['quote'] not in sources.get(ref.get('path'),''):
            raise ValueError('Source-evidenced split identity required: '+split)
        base,expected=expected_samples(root,spec)
        seen=set();paths=set()
        for index in range(len(dataset)):
            row=dataset.get_data_info(index)
            value=row.get('img_path')
            path=Path(value[0] if isinstance(value,(tuple,list)) else value).resolve(strict=True)
            if not path.is_relative_to(root) or not path.is_relative_to(base):raise ValueError('Dataset consumed an out-of-split image')
            relative=path.relative_to(base).as_posix()
            key=relative if relative in expected else path.name if path.name in expected else path.stem
            if key not in expected or key in seen:raise ValueError('Duplicate/unexpected sample consumed by '+split)
            seen.add(key);paths.add(str(path))
        if seen!=expected:raise ValueError('Incomplete split coverage: '+split)
        for other,old in physical.items():
            if paths & old:raise ValueError('Same physical input consumed across '+split+' and '+other)
        physical[split]=paths
        consumed[split]=dict(samples=len(seen),sample_root=str(base),manifest=spec.get('manifest'))
    return consumed
