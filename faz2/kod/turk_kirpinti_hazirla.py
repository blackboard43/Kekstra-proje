"""Enes'in turk_kirpinti setini dinov2_recog.py girdisine cevirir.

Kullanim: python turk_kirpinti_hazirla.py KIRPINTI_DIR SABLON_DIR OUT_DIR
- Her kirpinti tek goruntu, kutu = goruntunun tamami (kirpintida %10 pay zaten var).
- OUT/pool.json (destek), OUT/test.json (13 sinif), OUT/test_sablonlu.json (sablonu olan 11 sinif, 0-shot icin)
- OUT/templates/<sinif>/ : katalogdan eslenen sablonlar (hiz_20 ve durak icin resmi sablon yok)
"""
import json, os, shutil, sys
from PIL import Image

ESLEME = {  # sinif -> katalog kodlari
    'dur': ['TT-2'], 'girilmez': ['TT-4'], 'hiz_30': ['TT-29-30'],
    'ileri_veya_saga': ['TT-35d'], 'ileri_veya_sola': ['TT-35e'],
    'park_yasak': ['P-1'], 'park_yeri': ['P-3a'],
    'saga_donulmez': ['TT-26a'], 'sola_donulmez': ['TT-26b'],
    'saga_donus': ['TT-35g', 'TT-35a'], 'sola_donus': ['TT-35h', 'TT-35b'],
}
AYNA = 'saga_donulmez:sola_donulmez,ileri_veya_saga:ileri_veya_sola,saga_donus:sola_donus'


def coco(root, part, only=None):
    cls = sorted(os.listdir(os.path.join(root, part)))
    cats = [{'id': i + 1, 'name': c} for i, c in enumerate(cls) if only is None or c in only]
    cid = {c['name']: c['id'] for c in cats}
    imgs, anns = [], []
    for c in cls:
        if c not in cid:
            continue
        for f in sorted(os.listdir(os.path.join(root, part, c))):
            w, h = Image.open(os.path.join(root, part, c, f)).size
            n = len(imgs) + 1
            imgs.append({'id': n, 'file_name': f'{c}/{f}', 'width': w, 'height': h})
            anns.append({'id': n, 'image_id': n, 'category_id': cid[c], 'bbox': [0, 0, w, h], 'area': w * h, 'iscrowd': 0})
    return {'images': imgs, 'annotations': anns, 'categories': cats}


def main():
    root, tpl, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    for name, part, only in [('pool', 'destek', None), ('test', 'test', None), ('test_sablonlu', 'test', set(ESLEME))]:
        d = coco(root, part, only)
        json.dump(d, open(os.path.join(out, name + '.json'), 'w'))
        print(name, len(d['images']), 'kirpinti,', len(d['categories']), 'sinif')
    for c, codes in ESLEME.items():
        dst = os.path.join(out, 'templates', c); os.makedirs(dst, exist_ok=True)
        for code in codes:
            src = os.path.join(tpl, code)
            for f in os.listdir(src):
                if f.lower().endswith('.png'):
                    shutil.copy(os.path.join(src, f), os.path.join(dst, f'{code}_{f}'))
    print('sablonlu sinif:', len(ESLEME), '| ayna ciftleri:', AYNA)


if __name__ == '__main__':
    main()
