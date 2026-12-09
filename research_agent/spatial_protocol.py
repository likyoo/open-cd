"""One explicit source-evidenced PIL spatial protocol, shared by native and reference."""


def validate_spatial(spec, sources: dict) -> None:
    if spec is None: return
    if not isinstance(spec,dict) or spec.get('type')!='pil_tile_256_to_512_gt_positive':
        raise ValueError('Unsupported spatial protocol')
    for field,required in (('evidence','.resize((512,512))'),('label_evidence','>0')):
        cite=spec.get(field,{})
        if not isinstance(cite,dict) or not isinstance(cite.get('path'),str) or not isinstance(cite.get('quote'),str):
            raise ValueError('Spatial protocol requires exact source citations')
        quote=cite['quote']
        if len(quote.strip())<12 or quote not in sources.get(cite['path'],'') or required not in ''.join(quote.split()) or (field=='evidence' and ''.join(quote.split()).count('.resize((512,512))')<3):
            raise ValueError('Spatial resize/GT threshold not evidenced by author source')


def load_pair(paths):
    import numpy as np
    from PIL import Image
    arrays=[]
    for path in paths:
        with Image.open(path) as image:
            if image.size!=(256,256) or image.mode!='RGB': raise ValueError('Expected original 256 RGB tile')
            arrays.append(np.asarray(image.resize((512,512)),dtype=np.uint8))
    return arrays


def load_label(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as image:
        if image.size!=(256,256) or image.mode not in {'L','P','1'}: raise ValueError('Unsupported label mode/size')
        return (np.asarray(image.resize((512,512)),dtype=np.uint8)>0).astype(np.uint8)
