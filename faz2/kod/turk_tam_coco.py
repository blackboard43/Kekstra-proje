"""Ekip veri seti (Roboflow YOLOv8 zip) -> FUSED-Net icin COCO + k-shot bolmeleri.

Kullanim: python turk_tam_coco.py ROBOFLOW_ZIP KIRPINTILAR_CSV OUT_DIR
- Trafik isiklari (kirmizi/sari/yesil) atilir; 13 tabela sinifi, adlar kirpinti setiyle ayni.
- Bolme Enes'in grup bazli bolmesinden: goruntu, kirpintilar.csv'deki bolumune (destek/test) gider.
  csv'de olmayan goruntuler (yalniz isik ya da yalniz <16 px kutu) atilir.
- OUT/images/<ad>.jpg, OUT/turk_test.json, OUT/turk_pool.json,
  OUT/split/seed{s}/full_box_{k}shot_trainval.json (k = 1,3,5,10; s = 0,1,2):
  her sinif icin en az k kutu toplanana kadar destek goruntusu secilir, secilen goruntunun tum kutulari eklenir.
"""
import csv, io, json, os, random, sys, zipfile
from collections import defaultdict
from PIL import Image

AD = {'20': 'hiz_20', '30': 'hiz_30', 'dur': 'dur', 'durak': 'durak', 'girisyok': 'girilmez',
      'ilerisag': 'ileri_veya_saga', 'ilerisol': 'ileri_veya_sola', 'park': 'park_yeri', 'parkyasak': 'park_yasak',
      'sag': 'saga_donus', 'sagadonulmez': 'saga_donulmez', 'sol': 'sola_donus', 'soladonulmez': 'sola_donulmez'}


def main():
    zpath, csv_path, out = sys.argv[1:4]
    z = zipfile.ZipFile(zpath)
    names = None
    for line in z.read('data.yaml').decode().splitlines():
        if line.startswith('names:'):
            names = json.loads(line.split(':', 1)[1].strip().replace("'", '"'))
    cls = sorted(AD.values())
    cats = [{'id': i + 1, 'name': c, 'supercategory': 'tabela'} for i, c in enumerate(cls)]
    cid = {c['name']: c['id'] for c in cats}

    bolum = {}
    for r in csv.DictReader(open(csv_path, encoding='utf-8')):
        b = bolum.setdefault(r['kaynak_gorsel'], r['bolum'])
        assert b == r['bolum'], 'ayni goruntu iki bolumde: ' + r['kaynak_gorsel']

    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    data = {'destek': {'images': [], 'annotations': []}, 'test': {'images': [], 'annotations': []}}
    n_img = n_ann = 0
    for src, part in sorted(bolum.items()):
        lab = src.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
        im = Image.open(io.BytesIO(z.read(src))); W, H = im.size
        n_img += 1
        fname = f'{n_img:05d}.jpg'
        im.convert('RGB').save(os.path.join(out, 'images', fname), quality=95)
        d = data[part]
        d['images'].append({'id': n_img, 'file_name': fname, 'width': W, 'height': H, 'kaynak': src})
        for line in z.read(lab).decode().split('\n'):
            p = line.split()
            if len(p) != 5 or names[int(p[0])] not in AD:
                continue
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            bw, bh = w * W, h * H
            n_ann += 1
            d['annotations'].append({'id': n_ann, 'image_id': n_img, 'category_id': cid[AD[names[c]]],
                                     'bbox': [round((x - w / 2) * W, 2), round((y - h / 2) * H, 2), round(bw, 2), round(bh, 2)],
                                     'area': round(bw * bh, 2), 'iscrowd': 0})
    for part, fn in (('test', 'turk_test.json'), ('destek', 'turk_pool.json')):
        d = dict(data[part], categories=cats)
        json.dump(d, open(os.path.join(out, fn), 'w'))
        print(fn, len(d['images']), 'goruntu', len(d['annotations']), 'kutu')

    pool = data['destek']
    by_img = defaultdict(list)
    for a in pool['annotations']:
        by_img[a['image_id']].append(a)
    imgs = {i['id']: i for i in pool['images']}
    for s in (0, 1, 2):
        for k in (1, 3, 5, 10):
            rng = random.Random(1000 * s + k)
            chosen, cnt = set(), defaultdict(int)
            for c in cls:
                cand = sorted(i for i, an in by_img.items() if any(a['category_id'] == cid[c] for a in an))
                rng.shuffle(cand)
                for i in cand:
                    if cnt[c] >= k:
                        break
                    if i in chosen:
                        continue
                    chosen.add(i)
                    for a in by_img[i]:
                        cnt[cats[a['category_id'] - 1]['name']] += 1
            d = {'images': [imgs[i] for i in sorted(chosen)],
                 'annotations': [a for i in sorted(chosen) for a in by_img[i]], 'categories': cats}
            os.makedirs(os.path.join(out, 'split', f'seed{s}'), exist_ok=True)
            json.dump(d, open(os.path.join(out, 'split', f'seed{s}', f'full_box_{k}shot_trainval.json'), 'w'))
            if s == 0:
                print(f'k={k}: {len(chosen)} goruntu, sinif basina kutu min {min(cnt[c] for c in cls)} maks {max(cnt.values())}')


if __name__ == '__main__':
    main()
