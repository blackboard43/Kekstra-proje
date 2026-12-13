"""Uctan uca tespit: Asama 1 (sinif-bagimsiz kutular) + Asama 2 (DINOv2 tanima) -> COCO mAP (FUSED-Net ile ayni olcut).

Asama 1 kaynaklari (--det):
  gt    : yer-gercegi kutulari, skor 1. Ust sinir: yalnizca Asama 2 hatasi olculur.
  json  : COCO sonuc dosyasi [{image_id, bbox, score, category_id}]; kategori yok sayilir, kutular yeniden etiketlenir.
          {k}=shot ve {r}=tohum ile sablon olabilir, orn. FUSED-Net'in kendi kosusu:
          --det-json '/content/runs/bdtsd_{k}shot_rep{r}/inference/coco_instances_results.json'
          --keep-cls ile json oldugu gibi degerlendirilir (Asama 2 yok): FUSED-Net AP'sini yeniden uretme kontrolu.
  gdino : Grounding DINO sifir-atis ("traffic sign."); kutular --out/stage1_gdino.json onbellegine yazilir.
Asama 2: dinov2_recog.py ile ayni destek seti (sabit k-shot bolmesi + sablonlar), oznitelik ve siniflandirici.
Skor: det_skoru * sinif_olasiligi (--score mul|det|cls).
--bg 1: destek goruntulerinde GT ile ortusmeyen Asama-1 kutulari '__bg__' (arka plan) sinifi olarak eklenir
        (yalniz --det gdino; Asama 1 destek goruntulerinde de calistirilir).

Kullanim (Colab, BDTSD):
  python uctan_uca.py --test-json BDTSD/bdtsd_val.json --test-img-dir BDTSD/val \
     --pool-img-dir BDTSD/train_img --split-pattern 'BDTSD/split/seedfewx1/full_box_{k}shot_trainval.json' \
     --det gdino --shots 1,3,5,10 --seeds 0 --out OUT/
DINO_FAKE=1 ve --det gt|json ile model yuklemeden test edilebilir.
"""
import argparse, contextlib, csv, io, json, os, sys, time, zlib, random
from collections import defaultdict

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dinov2_recog as R  # noqa: E402

BG = '__bg__'


# ---------------------------------------------------------------- kutu araclari
def iou_one(a, B):
    """a: (x,y,w,h), B: (n,4) xywh -> (n,) IoU"""
    B = np.asarray(B, float).reshape(-1, 4)
    if not len(B):
        return np.zeros(0)
    iw = np.clip(np.minimum(a[0] + a[2], B[:, 0] + B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[1] + a[3], B[:, 1] + B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    inter = iw * ih
    return inter / (a[2] * a[3] + B[:, 2] * B[:, 3] - inter + 1e-9)


def nms(boxes, scores, thr):
    boxes, order, keep = np.asarray(boxes, float), np.argsort(-np.asarray(scores)), []
    while order.size:
        i = order[0]
        keep.append(int(i))
        order = order[1:][iou_one(boxes[i], boxes[order[1:]]) <= thr]
    return keep


def clean(dets, nms_thr, min_size, max_det):
    """dets: {img_id: [(bbox, score), ...]} -> sinif-bagimsiz NMS + boyut filtresi + ilk max_det"""
    out = {}
    for iid, lst in dets.items():
        lst = [(b, s) for b, s in lst if b[2] >= min_size and b[3] >= min_size]
        if lst:
            keep = nms([b for b, _ in lst], [s for _, s in lst], nms_thr)[:max_det]
            lst = [lst[i] for i in keep]
        out[iid] = lst
    return out


# ---------------------------------------------------------------- Asama 1
class GDino:
    def __init__(self, a, cache_path):
        self.a, self.cache_path, self.model = a, cache_path, None
        self.cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
        self.ms = []

    def _load(self):
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.torch = torch
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.proc = AutoProcessor.from_pretrained(self.a.gdino_model)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.a.gdino_model).to(self.dev).eval()

    def __call__(self, path, exif):
        key = os.path.abspath(path)
        if key in self.cache:
            return [(tuple(d[:4]), d[4]) for d in self.cache[key]]
        if self.model is None:
            self._load()
        im = Image.open(path)
        im = (ImageOps.exif_transpose(im) if exif else im).convert('RGB')
        W, H = im.size
        t0 = time.time()
        inp = self.proc(images=im, text=self.a.prompt, return_tensors='pt').to(self.dev)
        with self.torch.no_grad():
            out = self.model(**inp)
        kw = dict(text_threshold=self.a.text_thr, target_sizes=[(H, W)])
        try:
            r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=self.a.box_thr, **kw)[0]
        except TypeError:  # eski transformers
            r = self.proc.post_process_grounded_object_detection(out, inp.input_ids, box_threshold=self.a.box_thr, **kw)[0]
        if self.dev == 'cuda':
            self.torch.cuda.synchronize()
        self.ms.append(1000 * (time.time() - t0))
        dets = []
        for b, s in zip(r['boxes'].tolist(), r['scores'].tolist()):
            x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
            if x1 > x0 and y1 > y0:
                dets.append([round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2), round(float(s), 4)])
        self.cache[key] = dets
        if len(self.cache) % 50 == 0:
            self.save()
        return [(tuple(d[:4]), d[4]) for d in dets]

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.cache_path)), exist_ok=True)
        json.dump(self.cache, open(self.cache_path, 'w'))


def stage1(a, gt, img_path, k, seed, gd):
    """-> ({img_id: [(bbox, score)]}, kaynak etiketi)"""
    ids = gt.getImgIds()
    if a.det == 'gt':
        d = defaultdict(list)
        for an in gt.loadAnns(gt.getAnnIds(imgIds=ids, iscrowd=False)):
            d[an['image_id']].append((tuple(an['bbox']), 1.0))
        return {i: d.get(i, []) for i in ids}, 'gt'
    if a.det == 'json':
        p = a.det_json.format(k=k, r=seed)
        d = defaultdict(list)
        for r in json.load(open(p)):
            d[r['image_id']].append((tuple(r['bbox']), float(r['score'])))
        return {i: d.get(i, []) for i in ids}, p
    out = {}
    for n, i in enumerate(ids):
        out[i] = gd(img_path[i], a.exif)
        if (n + 1) % 100 == 0:
            print(f'  gdino {n + 1}/{len(ids)}', flush=True)
    gd.save()
    return out, 'gdino'


# ---------------------------------------------------------------- Asama 2
def support(bank, D, cfg, k, seed, bg_items):
    keys, labels, makers = [], [], []
    if cfg['source'] in ('real', 'both'):
        for it in D.real_support(k, seed):
            keys.append((it['key'], False)); labels.append(it['label'])
            makers.append(lambda it=it: R.crop(it))
    if cfg['source'] in ('template', 'both'):
        n = D.n_aug if cfg['tmpl_aug'] else 1
        for cls, paths in D.tpl.items():
            for p in paths:
                for j in range(n):
                    rs = zlib.crc32(f'{os.path.basename(p)}|{j}|{seed}'.encode())  # dinov2_recog ile ayni anahtar
                    keys.append(('tpl', p, j, seed, cfg['tmpl_aug'], False)); labels.append(cls)
                    makers.append(lambda p=p, rs=rs: R.render_template(p, random.Random(rs), bool(cfg['tmpl_aug']), D.pool))
    for it in bg_items:
        keys.append((it['key'], False)); labels.append(BG)
        makers.append(lambda it=it: R.crop(it))
    if not keys:
        return None, None
    return bank.get(cfg['backbone'], cfg['feat'], keys, lambda i: makers[i]()), labels


def bg_negatives(D, k, seed, gd, a):
    """destek goruntulerindeki, hicbir GT ile IoU >= bg_iou olmayan en yuksek skorlu Asama-1 kutulari"""
    by_img = defaultdict(list)
    for it in D.real_support(k, seed):
        by_img[it['img']].append(it['bbox'])
    out = []
    for path, gts in sorted(by_img.items()):
        dets = sorted(gd(path, a.exif), key=lambda t: -t[1])
        n = 0
        for b, s in dets:
            if b[2] < a.min_size or b[3] < a.min_size or iou_one(b, gts).max(initial=0) >= a.bg_iou:
                continue
            out.append({'key': f'bg:{path}:{",".join(f"{v:.1f}" for v in b)}', 'img': path, 'bbox': b,
                        'label': BG, 'exif': a.exif})
            n += 1
            if n >= a.bg_per_img:
                break
    gd.save()
    return out


def fit_proba(clf, Xs, ys, Xt, seed, tau):
    labs = sorted(set(ys))
    if clf == 'proto':
        y = np.array(ys)
        P = np.stack([Xs[y == l].mean(0) for l in labs])
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        z = (Xt @ P.T) / tau
        z = np.exp(z - z.max(1, keepdims=True))
        return labs, z / z.sum(1, keepdims=True)
    if len(labs) == 1:
        return labs, np.ones((len(Xt), 1))
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=float(os.environ.get('LR_C', '10')), max_iter=3000, random_state=seed).fit(Xs, ys)
    return list(m.classes_), m.predict_proba(Xt)


# ---------------------------------------------------------------- degerlendirme
def coco_eval(gt, res, use_cats=True):
    from pycocotools.cocoeval import COCOeval
    if not res:
        return [0.0] * 12, None
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(res)
        E = COCOeval(gt, dt, 'bbox')
        E.params.useCats = int(use_cats)
        E.evaluate(); E.accumulate(); E.summarize()
    return [float(v) for v in E.stats], E


def per_class_ap(E, gt):
    out = {}
    if E is None:
        return out
    prec = E.eval['precision']  # [T, R, K, A, M]
    for ki, cid in enumerate(E.params.catIds):
        p = prec[:, :, ki, 0, -1]
        out[gt.cats[cid]['name']] = round(float(p[p > -1].mean() * 100), 2) if (p > -1).any() else float('nan')
    return out


FIELDS = ['tag', 'det', 'backbone', 'feat', 'clf', 'source', 'tmpl_aug', 'bg', 'score', 'topk_cls', 'k', 'seed',
          'n_support', 'n_det', 'AP', 'AP50', 'AP75', 'AR100', 'agn_AP50', 'agn_AR100', 'ms_det', 'ms_crop']


def write(out, row, detail):
    os.makedirs(os.path.join(out, 'runs'), exist_ok=True)
    f = os.path.join(out, 'results.csv')
    new = not os.path.exists(f)
    with open(f, 'a', newline='') as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in FIELDS})
    name = '{tag}_{det}_{backbone}_{feat}_{clf}_{source}_bg{bg}_k{k}_s{seed}.json'.format(**row)
    json.dump(detail, open(os.path.join(out, 'runs', name), 'w'), ensure_ascii=False)


def summarize(out):
    rows = list(csv.DictReader(open(os.path.join(out, 'results.csv'))))
    cols = ['tag', 'det', 'backbone', 'feat', 'clf', 'source', 'tmpl_aug', 'bg', 'score', 'topk_cls', 'k']
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[c] for c in cols)].append(r)
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols + ['n_seeds', 'AP_mean', 'AP_std', 'AP50_mean', 'AP50_std', 'agn_AR100_mean'])
        for key, rs in sorted(g.items()):
            ap = np.array([float(r['AP']) for r in rs]); ap50 = np.array([float(r['AP50']) for r in rs])
            ar = np.array([float(r['agn_AR100']) for r in rs])
            w.writerow(list(key) + [len(rs), round(ap.mean(), 2), round(ap.std(), 2), round(ap50.mean(), 2),
                                    round(ap50.std(), 2), round(ar.mean(), 2)])
    print('ozet:', os.path.join(out, 'summary.csv'))


# ---------------------------------------------------------------- ana akis
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--test-json', required=True); ap.add_argument('--test-img-dir', required=True)
    ap.add_argument('--pool-json'); ap.add_argument('--pool-img-dir')
    ap.add_argument('--split-pattern'); ap.add_argument('--templates'); ap.add_argument('--n-aug', type=int, default=20)
    ap.add_argument('--mirror-pairs', default=''); ap.add_argument('--exif', action='store_true')
    ap.add_argument('--det', default='gdino', choices=['gt', 'json', 'gdino'])
    ap.add_argument('--det-json', help='--det json icin yol; {k} ve {r} (tohum) yer tutuculari olabilir')
    ap.add_argument('--keep-cls', action='store_true', help='json kategorilerini koru, Asama 2 yok (kontrol)')
    ap.add_argument('--gdino-model', default='IDEA-Research/grounding-dino-base')
    ap.add_argument('--prompt', default='traffic sign.')
    ap.add_argument('--box-thr', type=float, default=0.15); ap.add_argument('--text-thr', type=float, default=0.15)
    ap.add_argument('--nms', type=float, default=0.5); ap.add_argument('--min-size', type=float, default=6)
    ap.add_argument('--max-det', type=int, default=100)
    ap.add_argument('--backbone', default='base', choices=['small', 'base', 'large'])
    ap.add_argument('--feat', default='grid8', choices=['cls', 'grid8'])
    ap.add_argument('--clf', default='linear', choices=['proto', 'linear'])
    ap.add_argument('--source', default='both', choices=['real', 'template', 'both'])
    ap.add_argument('--tmpl-aug', type=int, default=1, choices=[0, 1])
    ap.add_argument('--tau', type=float, default=0.05, help='proto softmax sicakligi')
    ap.add_argument('--bg', type=int, default=0, choices=[0, 1])
    ap.add_argument('--bg-iou', type=float, default=0.1); ap.add_argument('--bg-per-img', type=int, default=3)
    ap.add_argument('--score', default='mul', choices=['mul', 'det', 'cls'])
    ap.add_argument('--topk-cls', type=int, default=1, help='kutu basina en olasi k sinif hipotezi')
    ap.add_argument('--fuse', default='', help='--keep-cls ile: virgullu w listesi; skor = s^(1-w) * p_dino^w')
    ap.add_argument('--shots', default='1,3,5,10'); ap.add_argument('--seeds', default='0')
    ap.add_argument('--out', required=True); ap.add_argument('--tag', default='e2e')
    a = ap.parse_args(argv)
    if a.det == 'json' and not a.det_json:
        ap.error('--det json icin --det-json gerekli')
    if a.bg and a.det != 'gdino':
        print('UYARI: --bg yalniz --det gdino ile; kapatildi'); a.bg = 0

    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.test_json)
    for an in gt.anns.values():  # eksik alanlar COCOeval'i bozmasin
        an.setdefault('area', an['bbox'][2] * an['bbox'][3]); an.setdefault('iscrowd', 0)
    name2cid = {c['name']: c['id'] for c in gt.loadCats(gt.getCatIds())}
    img_path = {i: os.path.join(a.test_img_dir, gt.imgs[i]['file_name']) for i in gt.getImgIds()}
    os.makedirs(a.out, exist_ok=True)
    D = None if a.keep_cls and not a.fuse else R.Data(argparse.Namespace(
        test_json=a.test_json, test_img_dir=a.test_img_dir, pool_json=a.pool_json, pool_img_dir=a.pool_img_dir,
        split_pattern=a.split_pattern, templates=a.templates, n_aug=a.n_aug, mirror_pairs=a.mirror_pairs, exif=a.exif))
    bank = R.Bank()
    gd = GDino(a, os.path.join(a.out, 'stage1_gdino.json')) if a.det == 'gdino' else None
    cfg = dict(backbone=a.backbone, feat=a.feat, clf=a.clf, source=a.source, tmpl_aug=a.tmpl_aug)

    for k in [int(s) for s in a.shots.split(',')]:
        for seed in [int(s) for s in a.seeds.split(',')]:
            t0 = time.time()
            if D is not None and a.split_pattern and '{r}' in a.split_pattern:  # tohum basina ayri k-shot bolmesi
                D.split_pattern = a.split_pattern.replace('{r}', str(seed))
            raw, src = stage1(a, gt, img_path, k, seed, gd)
            dets = clean(raw, a.nms, a.min_size, a.max_det)
            any_cid = gt.getCatIds()[0]
            agn = [{'image_id': i, 'bbox': list(b), 'score': s, 'category_id': any_cid}
                   for i, l in dets.items() for b, s in l]
            st_agn, _ = coco_eval(gt, agn, use_cats=False)
            row = dict(tag=a.tag, det=a.det, k=k, seed=seed, bg=a.bg, score=a.score, topk_cls=a.topk_cls,
                       agn_AP50=round(100 * st_agn[1], 2), agn_AR100=round(100 * st_agn[8], 2),
                       ms_det=round(float(np.mean(gd.ms)), 1) if gd and gd.ms else '', **cfg)
            variants = None
            if a.keep_cls and a.fuse:  # fuzyon: json sinifi korunur, skor = s^(1-w) * p_dino(sinif)^w
                recs = json.load(open(src))
                Xs, ys = support(bank, D, cfg, k, seed, [])
                items = [{'key': f'det:{img_path[r["image_id"]]}:{",".join(f"{v:.1f}" for v in r["bbox"])}',
                          'img': img_path[r['image_id']], 'bbox': tuple(r['bbox']), 'exif': a.exif} for r in recs]
                Xt = bank.get(a.backbone, a.feat, [(t['key'], False) for t in items],
                              lambda j: R.crop(items[j]), timing=True)
                labs, P = fit_proba(a.clf, Xs, ys, Xt, seed, a.tau)
                cid2j = {name2cid[l]: j for j, l in enumerate(labs) if l in name2cid}
                pc = np.array([P[n, cid2j[r['category_id']]] if r['category_id'] in cid2j else 0.0
                               for n, r in enumerate(recs)])
                row.update(n_support=len(ys), score='fuse')
                variants = []
                for w in [float(x) for x in a.fuse.split(',')]:
                    res = [dict(r, score=round(float(r['score'] ** (1 - w) * max(p, 1e-6) ** w), 5))
                           for r, p in zip(recs, pc)]
                    variants.append((dict(row, tag=f'{a.tag}_w{w:g}'), res))
            elif a.keep_cls:  # kontrol: json'u oldugu gibi degerlendir
                res = [r for r in json.load(open(src))]
                row.update(backbone='-', feat='-', clf='-', source='-', tmpl_aug='-', n_support=0)
            else:
                bg_items = bg_negatives(D, k, seed, gd, a) if a.bg else []
                Xs, ys = support(bank, D, cfg, k, seed, bg_items)
                if Xs is None:
                    print('atlandi: destek seti bos', k, seed); continue
                items = [{'key': f'det:{img_path[i]}:{",".join(f"{v:.1f}" for v in b)}', 'img': img_path[i],
                          'bbox': b, 'exif': a.exif, 'iid': i, 'ds': s} for i, l in dets.items() for b, s in l]
                res = []
                if items:
                    Xt = bank.get(a.backbone, a.feat, [(t['key'], False) for t in items],
                                  lambda j: R.crop(items[j]), timing=True)
                    labs, P = fit_proba(a.clf, Xs, ys, Xt, seed, a.tau)
                    fg = [j for j, l in enumerate(labs) if l != BG and l in name2cid]
                    for t, p in zip(items, P):
                        for j in sorted(fg, key=lambda j: -p[j])[:a.topk_cls]:
                            sc = {'mul': t['ds'] * p[j], 'det': t['ds'], 'cls': p[j]}[a.score]
                            res.append({'image_id': t['iid'], 'bbox': [round(float(v), 2) for v in t['bbox']],
                                        'score': round(float(sc), 5), 'category_id': name2cid[labs[j]]})
                row.update(n_support=len(ys), ms_crop=round(bank.ms.get((a.backbone, a.feat), 0), 2))
            for row, res in (variants or [(row, res)]):
                st, E = coco_eval(gt, res)
                row.update(n_det=len(res), AP=round(100 * st[0], 2), AP50=round(100 * st[1], 2),
                           AP75=round(100 * st[2], 2), AR100=round(100 * st[8], 2))
                write(a.out, row, {'row': row, 'stage1': src, 'per_class_AP': per_class_ap(E, gt)})
                json.dump(res, open(os.path.join(a.out, 'runs', f'dets_{row["tag"]}_{a.det}_k{k}_s{seed}.json'), 'w'))
                print(f"[{row['tag']}] det={a.det} k={k} s={seed} -> AP {row['AP']} AP50 {row['AP50']} "
                      f"AP75 {row['AP75']} | Asama1 sinifsiz AP50 {row['agn_AP50']} AR100 {row['agn_AR100']} | "
                      f"{len(res)} tespit ({time.time() - t0:.0f} s)", flush=True)
    summarize(a.out)


if __name__ == '__main__':
    main()
