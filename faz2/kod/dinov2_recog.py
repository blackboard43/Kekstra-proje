"""Asama 2: dondurulmus DINOv2 ile tabela tanima (0-shot sablon / k-shot) + 6 ablation.

Girdi COCO formatindadir; etiket olarak kategori ADI kullanilir (test, havuz ve sablon
klasorleri ayni isimleri paylasmalidir). Tanima, gercek (GT) kutular uzerinde yapilir;
uctan uca tespit (Asama 1 + 2) ayri bir betiktir.

Kullanim (Colab):
  python dinov2_recog.py run    --test-json T.json --test-img-dir T/ --pool-json P.json --pool-img-dir P/ \
                                [--templates SABLON_DIR] --shots 0,1,3,5,10 --seeds 0,1,2 --out OUT/
  python dinov2_recog.py ablate (ayni veri argumanlari) --shots 1,5 --seeds 0,1,2 --out OUT/
  python dinov2_recog.py compare OUT/runs/a.json OUT/runs/b.json      # sinif bazli Wilcoxon

Sablon klasoru: SABLON_DIR/<sinif_adi>/*.png (seffaf arka planli PNG tercih edilir).
DINO_FAKE=1 ortam degiskeni modeli yuklemeden sahte oznitelikle calistirir (yalnizca test icin).
"""
import argparse, csv, json, math, os, random, time, zlib
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

FAKE = os.environ.get('DINO_FAKE') == '1'
SIZE = 224
PAD = 0.10  # GT kutusuna her yandan eklenen pay


# ---------------------------------------------------------------- veri
def load_coco(path, img_dir, exif=False):
    d = json.load(open(path, encoding='utf-8'))
    cats = {c['id']: c['name'] for c in d['categories']}
    imgs = {i['id']: i for i in d['images']}
    items = []
    for a in d['annotations']:
        if a.get('iscrowd', 0) or a['category_id'] not in cats:
            continue
        x, y, w, h = a['bbox']
        if w < 2 or h < 2:
            continue
        items.append({'key': f"{os.path.basename(path)}:{a['id']}",
                      'img': os.path.join(img_dir, imgs[a['image_id']]['file_name']),
                      'bbox': (x, y, w, h), 'label': cats[a['category_id']], 'exif': exif})
    return items


_img_cache = {}


def open_img(path, exif):
    if path not in _img_cache:
        if len(_img_cache) > 64:
            _img_cache.clear()
        im = Image.open(path)
        _img_cache[path] = (ImageOps.exif_transpose(im) if exif else im).convert('RGB')
    return _img_cache[path]


def crop(item):
    im = open_img(item['img'], item['exif'])
    x, y, w, h = item['bbox']
    x0, y0 = max(0, x - PAD * w), max(0, y - PAD * h)
    x1, y1 = min(im.width, x + w + PAD * w), min(im.height, y + h + PAD * h)
    return im.crop((int(x0), int(y0), int(math.ceil(x1)), int(math.ceil(y1))))


def load_templates(root):
    out = defaultdict(list)
    if not root or not os.path.isdir(root):
        return out
    for cls in sorted(os.listdir(root)):
        p = os.path.join(root, cls)
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                    out[cls].append(os.path.join(p, f))
    return out


def sample_shots(pool, k, seed):
    by = defaultdict(list)
    for it in pool:
        by[it['label']].append(it)
    rng = random.Random(seed)
    sel = []
    for lab in sorted(by):
        lst = sorted(by[lab], key=lambda t: t['key'])
        sel += rng.sample(lst, min(k, len(lst)))
    return sel


# ---------------------------------------------------------------- sablon artirma (yalniz PIL)
def _persp_coeffs(src, dst):
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); B.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B.append(v)
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def _background(rng, bg_pool):
    r = rng.random()
    if bg_pool and r < 0.5:
        it = bg_pool[rng.randrange(len(bg_pool))]
        im = open_img(it['img'], it['exif'])
        m = min(im.width, im.height)
        s = rng.randint(min(m, SIZE // 2), m)  # kucuk goruntude tasma olmasin
        x, y = rng.randint(0, im.width - s), rng.randint(0, im.height - s)
        return im.crop((x, y, x + s, y + s)).resize((SIZE, SIZE))
    if r < 0.75:
        c0 = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
        c1 = np.array([rng.randint(0, 255) for _ in range(3)], np.float32)
        t = np.linspace(0, 1, SIZE, dtype=np.float32)[:, None, None]
        arr = np.broadcast_to(c0 * (1 - t) + c1 * t, (SIZE, SIZE, 3))
        return Image.fromarray(arr.astype(np.uint8))
    noise = np.random.default_rng(rng.randrange(1 << 30)).integers(0, 255, (SIZE // 8, SIZE // 8, 3), dtype=np.uint8)
    return Image.fromarray(noise).resize((SIZE, SIZE), Image.BICUBIC).filter(ImageFilter.GaussianBlur(3))


def render_template(path, rng, augment, bg_pool):
    t = Image.open(path).convert('RGBA')
    if not augment:  # ham: notr gri zemin, ortada, gercek kirpintidaki oranla
        s = 1 / (1 + 2 * PAD)
        sc = s * SIZE / max(t.size)
        t = t.resize((max(8, int(t.width * sc)), max(8, int(t.height * sc))), Image.BICUBIC)
        bg = Image.new('RGB', (SIZE, SIZE), (128, 128, 128))
        bg.paste(t, ((SIZE - t.width) // 2, (SIZE - t.height) // 2), t)
        return bg
    sc = rng.uniform(0.60, 0.92) * SIZE / max(t.size)
    t = t.resize((max(8, int(t.width * sc)), max(8, int(t.height * sc))), Image.BICUBIC)
    W, H, d = t.width, t.height, rng.uniform(0.0, 0.18)
    j = lambda: rng.uniform(-d, d)
    dst = [(j() * W, j() * H), (W + j() * W, j() * H), (W + j() * W, H + j() * H), (j() * W, H + j() * H)]
    mx, my = min(p[0] for p in dst), min(p[1] for p in dst)
    dst = [(x - mx, y - my) for x, y in dst]
    nw, nh = int(max(p[0] for p in dst)) + 1, int(max(p[1] for p in dst)) + 1
    t = t.transform((nw, nh), Image.PERSPECTIVE, _persp_coeffs([(0, 0), (W, 0), (W, H), (0, H)], dst), Image.BICUBIC)
    t = t.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC, expand=True)
    if max(t.size) > SIZE:
        f = SIZE / max(t.size)
        t = t.resize((max(8, int(t.width * f)), max(8, int(t.height * f))), Image.BICUBIC)
    bg = _background(rng, bg_pool)
    jx, jy = int(rng.uniform(-0.05, 0.05) * SIZE), int(rng.uniform(-0.05, 0.05) * SIZE)
    ox = min(max(0, (SIZE - t.width) // 2 + jx), SIZE - t.width)
    oy = min(max(0, (SIZE - t.height) // 2 + jy), SIZE - t.height)
    bg.paste(t, (ox, oy), t)
    bg = ImageEnhance.Brightness(bg).enhance(rng.uniform(0.5, 1.4))
    bg = ImageEnhance.Contrast(bg).enhance(rng.uniform(0.6, 1.4))
    bg = ImageEnhance.Color(bg).enhance(rng.uniform(0.6, 1.3))
    if rng.random() < 0.5:
        bg = bg.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 2.0)))
    if rng.random() < 0.5:  # uzak tabela: dusuk cozunurluk
        r = rng.randint(16, 64)
        bg = bg.resize((r, r), Image.BILINEAR).resize((SIZE, SIZE), Image.BILINEAR)
    return bg  # yatay cevirme BILEREK yok: ayna ciftleri (TT-26a/b) ayri siniftir


# ---------------------------------------------------------------- oznitelik
class Extractor:
    def __init__(self, backbone, feat, batch=64):
        self.feat, self.batch = feat, batch
        if FAKE:
            return
        import torch
        from transformers import AutoModel
        self.torch = torch
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.resnet = backbone == 'resnet50'  # karsilastirma tabani: ImageNet ResNet-50, global ortalama havuzlama
        if self.resnet:
            import torchvision
            r = torchvision.models.resnet50(weights='IMAGENET1K_V2')
            self.m = torch.nn.Sequential(*list(r.children())[:-1]).to(self.dev).eval()
        else:
            self.m = AutoModel.from_pretrained(f'facebook/dinov2-{backbone}').to(self.dev).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, ims):
        out = []
        for i in range(0, len(ims), self.batch):
            out.append(self._batch(ims[i:i + self.batch]))
        return np.concatenate(out) if out else np.zeros((0, 1), np.float32)

    def _batch(self, ims):
        arr = np.stack([np.asarray(im.convert('RGB').resize((SIZE, SIZE), Image.BICUBIC), np.float32) / 255 for im in ims])
        if FAKE:  # yalnizca test: renk ozeti
            g = 2 if self.feat == 'cls' else 8
            f = arr.reshape(len(ims), g, SIZE // g, g, SIZE // g, 3).mean((2, 4)).reshape(len(ims), -1)
            return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
        torch = self.torch
        import torch.nn.functional as F
        x = (torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.dev) - self.mean) / self.std
        if self.resnet:
            with torch.no_grad(), torch.autocast('cuda', enabled=self.dev == 'cuda'):
                f = F.normalize(self.m(x).flatten(1).float(), dim=-1)
            return f.cpu().numpy().astype(np.float32)
        with torch.no_grad(), torch.autocast('cuda', enabled=self.dev == 'cuda'):
            h = self.m(pixel_values=x).last_hidden_state.float()
        if self.feat == 'cls':
            f = F.normalize(h[:, 0], dim=-1)
        else:  # 8x8 konum koruyan yama izgarasi
            p = h[:, 1:]
            n = int(round(math.sqrt(p.shape[1])))
            p = p[:, -n * n:].reshape(len(ims), n, n, -1).permute(0, 3, 1, 2)
            p = F.normalize(F.adaptive_avg_pool2d(p, 8), dim=1)
            f = p.flatten(1) / 8.0  # toplam norm = 1
        return f.cpu().numpy().astype(np.float32)


class Bank:
    """(omurga, oznitelik) basina oznitelik onbellegi; ablation'lar ayni kirpintiyi tekrar hesaplamaz."""

    def __init__(self):
        self.ext, self.mem, self.ms = {}, {}, {}

    def get(self, backbone, feat, keys, make, timing=False):
        k = (backbone, feat)
        if k not in self.ext:
            self.ext[k] = Extractor(backbone, feat)
        mem = self.mem.setdefault(k, {})
        todo = [i for i, key in enumerate(keys) if key not in mem]
        if todo:
            ims = [make(i) for i in todo]
            t0 = time.time()
            f = self.ext[k](ims)
            if timing:  # yalnizca test kirpintilari: ms/kirpinti (Asama 2 gecikmesi)
                self.ms[k] = 1000 * (time.time() - t0) / len(todo)
            for i, v in zip(todo, f):
                mem[keys[i]] = v
        return np.stack([mem[key] for key in keys]) if keys else None


# ---------------------------------------------------------------- siniflandirici + metrik
def fit_predict(clf, Xs, ys, Xt, seed):
    labs = sorted(set(ys))
    if clf == 'proto':
        P = np.stack([Xs[np.array(ys) == l].mean(0) for l in labs])
        P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-8
        return [labs[i] for i in (Xt @ P.T).argmax(1)]
    if len(labs) == 1:
        return [labs[0]] * len(Xt)
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=float(os.environ.get('LR_C', '10')), max_iter=3000, random_state=seed)
    m.fit(Xs, ys)
    return list(m.predict(Xt))


def metrics(y, p, mirror_pairs):
    from sklearn.metrics import f1_score
    labs = sorted(set(y))
    acc = float(np.mean([a == b for a, b in zip(y, p)]))
    f1 = float(f1_score(y, p, labels=labs, average='macro', zero_division=0))
    per = {l: float(np.mean([b == l for a, b in zip(y, p) if a == l])) for l in labs}
    conf = Counter(zip(y, p))
    mir_n = mir_x = 0
    for a, b in mirror_pairs:
        mir_n += sum(1 for t in y if t in (a, b))
        mir_x += conf[(a, b)] + conf[(b, a)]
    mir = mir_x / mir_n if mir_n else float('nan')
    return acc, f1, per, mir, {f'{a}->{b}': c for (a, b), c in conf.items()}


# ---------------------------------------------------------------- deney
FIELDS = ['tag', 'backbone', 'feat', 'clf', 'source', 'tmpl_aug', 'flip', 'k', 'seed',
          'n_support', 'n_test', 'top1', 'macro_f1', 'mirror_conf', 'ms_per_crop']


class Data:
    def __init__(self, a):
        self.test = load_coco(a.test_json, a.test_img_dir, a.exif)
        self.pool = load_coco(a.pool_json, a.pool_img_dir, a.exif) if a.pool_json else []
        self.split_pattern, self.pool_img_dir, self.exif = a.split_pattern, a.pool_img_dir, a.exif
        self.tpl = load_templates(a.templates)
        self.n_aug = a.n_aug
        self.mirror = [tuple(p.split(':')) for p in a.mirror_pairs.split(',') if ':' in p]
        test_labs = set(t['label'] for t in self.test)
        miss = sorted(set(self.tpl) - test_labs)
        if miss:
            print('UYARI: test setinde olmayan sablon siniflari (yok sayilir):', miss)
        self.tpl = {k: v for k, v in self.tpl.items() if k in test_labs}
        print(f'test kirpinti: {len(self.test)} | havuz: {len(self.pool)} | sablon sinifi: {len(self.tpl)} | sinif: {len(test_labs)}')

    def real_support(self, k, seed):
        if k == 0:
            return []
        if self.split_pattern:  # sabit bolme (FUSED-Net ile ayni ornekler)
            return load_coco(self.split_pattern.format(k=k), self.pool_img_dir, self.exif)
        return sample_shots(self.pool, k, seed)


def run_one(bank, D, cfg, k, seed, tag):
    B, Fe = cfg['backbone'], cfg['feat']
    flips = [False, True] if cfg['flip'] else [False]
    keys, labels, makers = [], [], []
    if cfg['source'] in ('real', 'both'):
        for it in D.real_support(k, seed):
            for fl in flips:
                keys.append((it['key'], fl)); labels.append(it['label'])
                makers.append(lambda it=it, fl=fl: ImageOps.mirror(crop(it)) if fl else crop(it))
    if cfg['source'] in ('template', 'both'):
        n = D.n_aug if cfg['tmpl_aug'] else 1
        bg = D.pool  # arka plan yalniz havuzdan (test sizintisi yok)
        for cls, paths in D.tpl.items():
            for p in paths:
                for j in range(n):
                    for fl in flips:
                        rs = zlib.crc32(f'{os.path.basename(p)}|{j}|{seed}'.encode())  # surecten bagimsiz tohum
                        keys.append(('tpl', p, j, seed, cfg['tmpl_aug'], fl)); labels.append(cls)
                        makers.append(lambda p=p, rs=rs, fl=fl: (lambda im: ImageOps.mirror(im) if fl else im)(
                            render_template(p, random.Random(rs), bool(cfg['tmpl_aug']), bg)))
    if not keys:
        return None
    Xs = bank.get(B, Fe, keys, lambda i: makers[i]())
    Xt = bank.get(B, Fe, [(t['key'], False) for t in D.test], lambda i: crop(D.test[i]), timing=True)
    pred = fit_predict(cfg['clf'], Xs, labels, Xt, seed)
    y = [t['label'] for t in D.test]
    acc, f1, per, mir, conf = metrics(y, pred, D.mirror)
    row = dict(tag=tag, k=k, seed=seed, n_support=len(keys), n_test=len(y), top1=round(acc, 4),
               macro_f1=round(f1, 4), mirror_conf=round(mir, 4) if mir == mir else '',
               ms_per_crop=round(bank.ms.get((B, Fe), 0), 2), **cfg)
    return row, {'row': row, 'per_class_acc': per, 'confusion': conf}


def write(out, row, detail):
    os.makedirs(os.path.join(out, 'runs'), exist_ok=True)
    f = os.path.join(out, 'results.csv')
    new = not os.path.exists(f)
    with open(f, 'a', newline='') as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in FIELDS})
    name = '{tag}_{backbone}_{feat}_{clf}_{source}_aug{tmpl_aug}_flip{flip}_k{k}_s{seed}.json'.format(**row)
    json.dump(detail, open(os.path.join(out, 'runs', name), 'w'), ensure_ascii=False, indent=1)


def summarize(out):
    rows = list(csv.DictReader(open(os.path.join(out, 'results.csv'))))
    g = defaultdict(list)
    cols = ['tag', 'backbone', 'feat', 'clf', 'source', 'tmpl_aug', 'flip', 'k']
    for r in rows:
        g[tuple(r[c] for c in cols)].append(r)
    with open(os.path.join(out, 'summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols + ['n_seeds', 'top1_mean', 'top1_std', 'f1_mean', 'f1_std', 'mirror_mean'])
        for key, rs in sorted(g.items()):
            a = np.array([float(r['top1']) for r in rs]); f = np.array([float(r['macro_f1']) for r in rs])
            m = [float(r['mirror_conf']) for r in rs if r['mirror_conf'] not in ('', 'nan')]
            w.writerow(list(key) + [len(rs), round(a.mean(), 4), round(a.std(), 4), round(f.mean(), 4),
                                    round(f.std(), 4), round(float(np.mean(m)), 4) if m else ''])
    print('ozet:', os.path.join(out, 'summary.csv'))


def ablation_grid(has_tpl):
    base = dict(backbone='base', feat='grid8', clf='linear', source='both' if has_tpl else 'real', tmpl_aug=1, flip=0)
    factors = [('source', ['real', 'template', 'both'] if has_tpl else ['real']),  # A1 sablon kullanimi
               ('feat', ['cls', 'grid8']),                                       # A2 oznitelik
               ('clf', ['proto', 'linear']),                                      # A3 siniflandirici
               ('tmpl_aug', [0, 1] if has_tpl else [1]),                          # A4 sablon artirma
               ('backbone', ['small', 'base', 'large']),                          # A5 omurga
               ('flip', [0, 1])]                                                  # A6 yatay cevirme
    seen, grid = {tuple(sorted(base.items()))}, [('base', base)]
    for name, vals in factors:
        for v in vals:
            c = dict(base, **{name: v})
            sig = tuple(sorted(c.items()))
            if sig not in seen:
                seen.add(sig); grid.append((name, c))
    return grid


def cmd_run(a, grid):
    D = Data(a)
    bank = Bank()
    shots = [int(s) for s in a.shots.split(',')]
    seeds = [int(s) for s in a.seeds.split(',')]
    for gname, cfg in grid:
        if cfg['source'] != 'real' and not D.tpl:
            print('atlandi (sablon yok):', cfg); continue
        for k in shots:
            if k == 0 and cfg['source'] == 'real':
                continue
            for seed in (seeds if (k > 0 and not D.split_pattern) or cfg['source'] != 'real' else seeds[:1]):
                r = run_one(bank, D, cfg, k, seed, a.tag or gname)
                if r is None:
                    continue
                write(a.out, *r)
                row = r[0]
                print(f"[{row['tag']}] {cfg} k={k} s={seed} -> top1={row['top1']} f1={row['macro_f1']} "
                      f"ayna={row['mirror_conf']} ({row['ms_per_crop']} ms/kirpinti)", flush=True)
    summarize(a.out)


def cmd_compare(a):
    from scipy.stats import wilcoxon
    A, Bd = json.load(open(a.a)), json.load(open(a.b))
    labs = sorted(set(A['per_class_acc']) & set(Bd['per_class_acc']))
    x = [A['per_class_acc'][l] for l in labs]; y = [Bd['per_class_acc'][l] for l in labs]
    d = np.array(y) - np.array(x)
    if np.allclose(d, 0):
        print('fark yok'); return
    s = wilcoxon(x, y)
    print(f'sinif: {len(labs)} | ort. fark (B-A): {d.mean():+.4f} | Wilcoxon W={s.statistic:.1f} p={s.pvalue:.4g}',
          '-> anlamli (a=0.05)' if s.pvalue < 0.05 else '-> anlamli degil')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('run', 'ablate'):
        p = sub.add_parser(name)
        p.add_argument('--test-json', required=True); p.add_argument('--test-img-dir', required=True)
        p.add_argument('--pool-json'); p.add_argument('--pool-img-dir')
        p.add_argument('--split-pattern', help='sabit k-shot bolmesi, orn. .../full_box_{k}shot_trainval.json')
        p.add_argument('--templates'); p.add_argument('--n-aug', type=int, default=20)
        p.add_argument('--mirror-pairs', default='', help='orn. TT-26a:TT-26b,TT-27a:TT-27b')
        p.add_argument('--exif', action='store_true', help='EXIF yonunu uygula (Turk seti: GDINO kutulari boyle uretildi)')
        p.add_argument('--shots', default='0,1,3,5,10'); p.add_argument('--seeds', default='0,1,2')
        p.add_argument('--out', required=True); p.add_argument('--tag', default='')
        if name == 'run':
            p.add_argument('--backbone', default='base', choices=['small', 'base', 'large', 'resnet50'])
            p.add_argument('--feat', default='grid8', choices=['cls', 'grid8'])
            p.add_argument('--clf', default='linear', choices=['proto', 'linear'])
            p.add_argument('--source', default='both', choices=['real', 'template', 'both'])
            p.add_argument('--tmpl-aug', type=int, default=1, choices=[0, 1])
            p.add_argument('--flip', type=int, default=0, choices=[0, 1])
    p = sub.add_parser('compare'); p.add_argument('a'); p.add_argument('b')
    a = ap.parse_args(argv)
    if a.cmd == 'compare':
        return cmd_compare(a)
    if a.cmd == 'run':
        cfg = dict(backbone=a.backbone, feat=a.feat, clf=a.clf, source=a.source, tmpl_aug=a.tmpl_aug, flip=a.flip)
        return cmd_run(a, [('main', cfg)])
    has_tpl = bool(load_templates(a.templates))
    cmd_run(a, ablation_grid(has_tpl))


if __name__ == '__main__':
    main()
