"""BDTSD'yi Detectron2'nin zaten kullandigi olcege onceden kucult (veri yukleme darbogazi icin).

Kisa kenar <= 800, uzun kenar <= 1333 (Detectron2 ResizeShortestEdge varsayilanlari). EXIF yonu
Detectron2'deki gibi uygulanir, cikti EXIF'siz kaydedilir. Tum COCO json'larinda bbox/area/width/height
ayni oranla olceklenir. Girdi klasoru degismez; cikti ayri klasore yazilir.

Kullanim: python bdtsd_kucult.py GIRDI_BDTSD CIKTI_BDTSD [--short 800 --long 1333 --workers N]
"""
import argparse, glob, json, os, shutil
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageOps

IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def scale_for(w, h, short, long):
    return min(short / min(w, h), long / max(w, h), 1.0)


def resize_one(args):
    src, dst, short, long = args
    im = ImageOps.exif_transpose(Image.open(src))
    w, h = im.size
    s = scale_for(w, h, short, long)
    if s < 1.0:
        im = im.resize((round(w * s), round(h * s)), Image.BILINEAR)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.convert('RGB').save(dst, quality=95)
    return os.path.relpath(src), (w, h), im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('dst')
    ap.add_argument('--short', type=int, default=800); ap.add_argument('--long', type=int, default=1333)
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()
    src, dst = os.path.abspath(a.src), os.path.abspath(a.dst)

    imgs = [p for p in glob.glob(os.path.join(src, '**', '*'), recursive=True)
            if p.lower().endswith(IMG_EXT) and os.path.isfile(p)]
    jobs = [(p, os.path.join(dst, os.path.relpath(p, src)), a.short, a.long) for p in imgs]
    sizes = {}  # dosya adi -> (eski, yeni) boyut; COCO json'lari file_name ile eslesir
    with ProcessPoolExecutor(a.workers) as ex:
        for rel, old, new in ex.map(resize_one, jobs, chunksize=16):
            sizes.setdefault(os.path.basename(rel), set()).add((old, new))
    amb = [k for k, v in sizes.items() if len(v) > 1]
    if amb:
        raise SystemExit(f'ayni ada sahip farkli boyutlu goruntu var, json eslemesi belirsiz: {amb[:5]}')
    sizes = {k: next(iter(v)) for k, v in sizes.items()}
    print('goruntu:', len(sizes), '| ornek:', list(sizes.items())[:2])

    n_json = n_box = 0
    for p in glob.glob(os.path.join(src, '**', '*.json'), recursive=True):
        d = json.load(open(p, encoding='utf-8'))
        out = os.path.join(dst, os.path.relpath(p, src))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if not (isinstance(d, dict) and 'images' in d and 'annotations' in d):
            shutil.copy(p, out); continue
        missing = [im['file_name'] for im in d['images'] if os.path.basename(im['file_name']) not in sizes]
        if missing:  # FUSED-Net'in kullanmadigi ek bolmeler olabilir: atla, sessizce bozma
            print(f'UYARI atlandi {os.path.relpath(p, src)}: {len(missing)} goruntu yok (orn. {missing[0]})')
            continue
        fx = {}
        for im in d['images']:
            (ow, oh), (nw, nh) = sizes[os.path.basename(im['file_name'])]
            fx[im['id']] = (nw / ow, nh / oh)
            im['width'], im['height'] = nw, nh
        for an in d['annotations']:
            sx, sy = fx[an['image_id']]
            x, y, w, h = an['bbox']
            an['bbox'] = [x * sx, y * sy, w * sx, h * sy]
            if 'area' in an:
                an['area'] = an['area'] * sx * sy
            if isinstance(an.get('segmentation'), list):
                an['segmentation'] = [[v * (sx if i % 2 == 0 else sy) for i, v in enumerate(poly)]
                                      for poly in an['segmentation']]
            n_box += 1
        json.dump(d, open(out, 'w', encoding='utf-8'))
        n_json += 1
    for p in glob.glob(os.path.join(src, '**', '*'), recursive=True):  # diger dosyalar (classNames.txt vb.)
        out = os.path.join(dst, os.path.relpath(p, src))
        if os.path.isfile(p) and not p.lower().endswith(IMG_EXT + ('.json', '.zip')) and not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True); shutil.copy(p, out)
    print(f'json: {n_json} | olceklenen kutu: {n_box} -> {dst}')


if __name__ == '__main__':
    main()
