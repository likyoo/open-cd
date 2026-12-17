"""Read-only, bounded observations of the configured real dataset for the coding worker."""

from pathlib import Path
import struct


def inspect_data(root: Path, relative: str = '.') -> dict:
    root=root.resolve(strict=True)
    path=(root/relative).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError('Data observation must stay inside OPENCD_DATA_ROOT')
    if path.is_dir():
        entries=sorted(path.iterdir(),key=lambda p:p.name)
        return dict(path=path.relative_to(root).as_posix(),truncated=len(entries)>100,
                    entries=[dict(name=p.name,kind='directory' if p.is_dir() else 'file') for p in entries[:100]])
    result=dict(path=path.relative_to(root).as_posix(),bytes=path.stat().st_size)
    if path.suffix.lower() in {'.txt','.csv','.json','.md','.yaml','.yml'}:
        if path.stat().st_size > 1024**2:
            raise ValueError('Data manifest observation exceeds 1 MiB budget')
        result['text']=path.read_text(encoding='utf-8-sig',errors='replace')[:24000]
    else:
        with path.open('rb') as stream:
            header=stream.read(32)
        if header.startswith(b'\x89PNG\r\n\x1a\n'):
            result.update(format='PNG',width=struct.unpack('>I',header[16:20])[0],height=struct.unpack('>I',header[20:24])[0],
                          bit_depth=header[24],channels={0:1,2:3,3:1,4:2,6:4}.get(header[25]))
        elif header[:2] in {b'II',b'MM'}:
            result['format']='TIFF; preserve bands and bit depth in runtime reader'
        else:
            result['format']='requires source-bound runtime reader'
    return result
