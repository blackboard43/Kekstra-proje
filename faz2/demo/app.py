"""Gradio demo: az etiketli Turk trafik tabelasi tespiti ve tanima (BIL-028).

Hat: FUSED-Net (Asama 1, kutu + sinif) -> dondurulmus DINOv2 yeniden puanlama (Asama 2, fuzyon)
     skor = s_fn^(1-w) * p_dino(sinif)^w
Sekmeler: 1) tespit + tanima  2) yeni sinif ogret (yeniden egitim yok)  3) sonuclar

Kullanim:
  python app.py --assets ASSETS_DIR [--shot 10] [--backbone base] [--share]
ASSETS_DIR:
  models/fusednet_turk_{k}shot_rep0.pth + .yaml   (Colab hucre 15 ciktisi)
  destek/<sinif>/*.jpg      (turk_kirpinti destek havuzu)
  templates/<sinif>/*.png   (turk_kirpinti_hazirla.py ciktisi)
  ornekler/*.jpg            (ornek test goruntuleri)
  dets/<ornek_adi>.json     (istege bagli: onceden hesaplanmis FUSED-Net tespitleri; detectron2 yoksa bunlar kullanilir)
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kod'))
import dinov2_recog as R  # noqa: E402

AD = {  # sinif -> ekranda gorunen ad
    'dur': 'DUR', 'durak': 'Durak', 'girilmez': 'Girilmez', 'hiz_20': 'Azami hiz 20', 'hiz_30': 'Azami hiz 30',
    'ileri_veya_saga': 'Ileri veya saga', 'ileri_veya_sola': 'Ileri veya sola', 'park_yasak': 'Park yasak',
    'park_yeri': 'Park yeri', 'saga_donulmez': 'Saga donulmez', 'saga_donus': 'Saga donus',
    'sola_donulmez': 'Sola donulmez', 'sola_donus': 'Sola donus'}
RENK = [(230, 25, 75), (60, 180, 75), (255, 140, 0), (0, 130, 200), (145, 30, 180), (70, 240, 240), (240, 50, 230),
        (128, 128, 0), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128), (128, 128, 128)]


# ------------------------------------------------------------------ Asama 1: FUSED-Net
class Detector:
    """detectron2 varsa FUSED-Net agirligiyla calisir; yoksa assets/dets/*.json onceden hesaplanmis tespitleri okur."""

    def __init__(self, assets, shot, classes):
        self.classes, self.pred, self.dets_dir = classes, None, os.path.join(assets, 'dets')
        try:
            from detectron2.config import get_cfg
            from detectron2.engine import DefaultPredictor
        except ImportError:
            print('detectron2 yok -> onceden hesaplanmis tespitler kullanilacak:', self.dets_dir)
            return
        import torch
        base = os.path.join(assets, 'models', f'fusednet_turk_{shot}shot_rep0')
        cfg = get_cfg()
        cfg.set_new_allowed(True)
        cfg.merge_from_file(base + '.yaml')
        cfg.MODEL.WEIGHTS = base + '.pth'
        cfg.MODEL.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.05
        cfg.DATASETS.TEST = ()
        self.pred = DefaultPredictor(cfg)
        print('FUSED-Net yuklendi:', base, cfg.MODEL.DEVICE)

    def __call__(self, img, name=None):
        """-> [(x, y, w, h), skor, sinif_adi]"""
        if self.pred is None:
            p = os.path.join(self.dets_dir, (name or '') + '.json')
            if not name or not os.path.exists(p):
                raise RuntimeError('detectron2 kurulu degil ve bu goruntu icin hazir tespit yok (yalniz ornekler calisir).')
            return [(tuple(d['bbox']), d['score'], d['sinif']) for d in json.load(open(p))]
        out = self.pred(np.asarray(img)[:, :, ::-1])['instances'].to('cpu')  # BGR
        res = []
        for b, s, c in zip(out.pred_boxes.tensor.numpy(), out.scores.numpy(), out.pred_classes.numpy()):
            x0, y0, x1, y1 = map(float, b)
            res.append(((x0, y0, x1 - x0, y1 - y0), float(s), self.classes[int(c)]))
        return res


# ------------------------------------------------------------------ Asama 2: DINOv2
class Recognizer:
    def __init__(self, assets, shot, backbone, n_aug=20, seed=0):
        self.ext = R.Extractor(backbone, 'grid8')
        self.backbone, self.shot, self.n_aug, self.seed = backbone, shot, n_aug, seed
        self.X, self.y = [], []
        cache = os.path.join(assets, f'destek_oznitelik_{backbone}_k{shot}.npz')
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True)
            self.X, self.y = list(z['X']), list(z['y'])
        else:
            rng = random.Random(seed)
            ims, labs = [], []
            d = os.path.join(assets, 'destek')
            for c in sorted(os.listdir(d)):
                fs = sorted(os.listdir(os.path.join(d, c)))
                for f in rng.sample(fs, min(shot, len(fs))):
                    ims.append(Image.open(os.path.join(d, c, f)).convert('RGB')); labs.append(c)
            t = os.path.join(assets, 'templates')
            for c in sorted(os.listdir(t)) if os.path.isdir(t) else []:
                for f in sorted(os.listdir(os.path.join(t, c))):
                    for j in range(n_aug):
                        ims.append(R.render_template(os.path.join(t, c, f), random.Random(f'{f}|{j}|{seed}'), True, []))
                        labs.append(c)
            self.X, self.y = list(self.ext(ims)), labs
            np.savez(cache, X=np.stack(self.X), y=np.array(labs))
        self.base_n = len(self.y)
        self.fit()

    def fit(self):
        from sklearn.linear_model import LogisticRegression
        self.m = LogisticRegression(C=10, max_iter=3000, random_state=self.seed).fit(np.stack(self.X), self.y)
        self.labels = [str(c) for c in self.m.classes_]

    def add_class(self, name, images, templates):
        ims = [im.convert('RGB') for im in images]
        import tempfile
        for t in templates:  # sablon: ayni artirma ile n_aug ornek
            p = os.path.join(tempfile.gettempdir(), '_demo_sablon.png')
            t.save(p)
            ims += [R.render_template(p, random.Random(f'yeni|{j}'), True, []) for j in range(self.n_aug)]
        if not ims:
            return 0
        self.X += list(self.ext(ims)); self.y += [name] * len(ims)
        self.fit()
        return len(ims)

    def reset(self):
        self.X, self.y = self.X[:self.base_n], self.y[:self.base_n]
        self.fit()

    def proba(self, crops):
        return self.m.predict_proba(self.ext(crops)) if crops else np.zeros((0, len(self.labels)))


def kirp(img, b):
    x, y, w, h = b
    x0, y0 = max(0, x - R.PAD * w), max(0, y - R.PAD * h)
    x1, y1 = min(img.width, x + w + R.PAD * w), min(img.height, y + h + R.PAD * h)
    return img.crop((int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))))


def nms(dets, thr=0.5):
    keep = []
    for d in sorted(dets, key=lambda d: -d['skor']):
        x, y, w, h = d['bbox']
        ok = True
        for k in keep:
            X, Y, W, H = k['bbox']
            iw, ih = max(0, min(x + w, X + W) - max(x, X)), max(0, min(y + h, Y + H) - max(y, Y))
            if iw * ih / (w * h + W * H - iw * ih + 1e-9) > thr:
                ok = False; break
        if ok:
            keep.append(d)
    return keep


def ciz(img, dets):
    im = img.copy(); dr = ImageDraw.Draw(im)
    lw = max(2, im.width // 400)
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', max(14, im.width // 70))
    except OSError:
        font = ImageFont.load_default()
    names = sorted(set(d['sinif'] for d in dets))
    for d in dets:
        x, y, w, h = d['bbox']; c = RENK[names.index(d['sinif']) % len(RENK)]
        dr.rectangle([x, y, x + w, y + h], outline=c, width=lw)
        t = f"{AD.get(d['sinif'], d['sinif'])} {d['skor']:.2f}"
        tb = dr.textbbox((x, y), t, font=font)
        ty = y - (tb[3] - tb[1]) - 4 if y > (tb[3] - tb[1]) + 4 else y + h + 2
        dr.rectangle([x, ty, x + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 4], fill=c)
        dr.text((x + 3, ty), t, fill='white', font=font)
    return im


# ------------------------------------------------------------------ hat
class Pipeline:
    def __init__(self, a):
        self.assets = a.assets
        tdir = os.path.join(a.assets, 'templates')
        self.templates = {c: os.path.join(tdir, c, sorted(os.listdir(os.path.join(tdir, c)))[0])
                          for c in sorted(os.listdir(tdir))} if os.path.isdir(tdir) else {}
        classes = sorted(os.listdir(os.path.join(a.assets, 'destek')))
        self.det = Detector(a.assets, a.shot, classes)
        self.rec = Recognizer(a.assets, a.shot, a.backbone)

    def run(self, img, name, mode, w, thr):
        t0 = time.time()
        raw = self.det(img, name)
        t1 = time.time()
        crops = [kirp(img, b) for b, _, _ in raw]
        P = self.rec.proba(crops)
        t2 = time.time()
        L = self.rec.labels
        dets = []
        for (b, s, c), p in zip(raw, P):
            j = int(np.argmax(p))
            if mode == 'Yalniz FUSED-Net':
                dets.append(dict(bbox=b, sinif=c, skor=s, s_fn=s, p_dino=float(p[L.index(c)]) if c in L else 0.0))
            elif mode == 'Fuzyon (FUSED-Net sinifi + DINOv2 puani)':
                pc = float(p[L.index(c)]) if c in L else 1e-6
                dets.append(dict(bbox=b, sinif=c, skor=s ** (1 - w) * max(pc, 1e-6) ** w, s_fn=s, p_dino=pc))
            else:  # DINOv2 sinifi (yeni ogretilen siniflar icin)
                dets.append(dict(bbox=b, sinif=L[j], skor=s ** (1 - w) * float(p[j]) ** w, s_fn=s, p_dino=float(p[j])))
        if mode == 'DINOv2 sinifi (yeni siniflar dahil)':
            dets = nms(dets)
        dets = [d for d in dets if d['skor'] >= thr]
        ms = dict(asama1=1000 * (t1 - t0), asama2=1000 * (t2 - t1))
        return dets, ms


def build_ui(pipe, ornekler, results_md):
    import gradio as gr
    MOD = ['Fuzyon (FUSED-Net sinifi + DINOv2 puani)', 'Yalniz FUSED-Net', 'DINOv2 sinifi (yeni siniflar dahil)']

    def tespit(img_path, mode, w, thr):
        if not img_path:
            return None, [], '', None
        img = Image.open(img_path).convert('RGB')
        name = os.path.splitext(os.path.basename(img_path))[0]
        try:
            dets, ms = pipe.run(img, name, mode, w, thr)
        except RuntimeError as e:
            raise gr.Error(str(e))
        rows = [[AD.get(d['sinif'], d['sinif']), round(d['s_fn'], 3), round(d['p_dino'], 3), round(d['skor'], 3)]
                for d in sorted(dets, key=lambda d: -d['skor'])]
        sab = [(pipe.templates[d['sinif']], AD.get(d['sinif'], d['sinif'])) for d in dets if d['sinif'] in pipe.templates]
        sab = list(dict(sab).items())
        info = (f"{len(dets)} tabela | Asama 1 (FUSED-Net): {ms['asama1']:.0f} ms | "
                f"Asama 2 (DINOv2, {len(dets)} kirpinti): {ms['asama2']:.0f} ms")
        return ciz(img, dets), rows, info, sab

    def ogret(name, files, tmpl):
        name = (name or '').strip().replace(' ', '_')
        if not name:
            raise gr.Error('Sinif adi gir.')
        ims = [Image.open(f if isinstance(f, str) else f.name) for f in (files or [])]
        tm = [Image.open(tmpl).convert('RGBA')] if tmpl else []
        n = pipe.rec.add_class(name, ims, tm)
        if not n:
            raise gr.Error('En az bir ornek kirpinti ya da sablon yukle.')
        return (f"'{name}' eklendi: {len(ims)} gercek ornek + {len(tm)} sablon ({n} oznitelik). Yeniden egitim yok, "
                f"yalniz dogrusal siniflandirici yeniden kuruldu. Toplam sinif: {len(pipe.rec.labels)}. "
                f"Sekme 1'de 'DINOv2 sinifi' modunu sec.")

    def sifirla():
        pipe.rec.reset()
        return f'Sifirlandi. Sinif sayisi: {len(pipe.rec.labels)}'

    def canli_tespit(img, mode, w, thr):
        if img is None:
            return None, 'Kamera bekleniyor...'
        rgb = img.convert('RGB')
        dets, ms = pipe.run(rgb, None, mode, w, thr)
        toplam = ms['asama1'] + ms['asama2']
        fps = 1000.0 / max(toplam, 1.0)
        bilgi = (f"{len(dets)} tabela | Asama 1: {ms['asama1']:.0f} ms | "
                 f"Asama 2: {ms['asama2']:.0f} ms | Toplam: {toplam:.0f} ms ({fps:.1f} FPS)")
        return ciz(rgb, dets), bilgi

    with gr.Blocks(title='Az etiketli Turk tabela tanima') as ui:
        gr.Markdown('## Az etiketli ve sifir atisli Turk trafik tabelasi tespiti ve tanima\n'
                    'FUSED-Net (Asama 1) + dondurulmus DINOv2 yeniden puanlama (Asama 2). BIL-028, 2026.')
        with gr.Tab('1. Tespit ve tanima'):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(type='filepath', label='Goruntu')
                    mode = gr.Radio(MOD, value=MOD[0], label='Mod')
                    w = gr.Slider(0, 1, 0.5, step=0.05, label='w (DINOv2 agirligi)')
                    thr = gr.Slider(0, 1, 0.3, step=0.05, label='Guven esigi')
                    btn = gr.Button('Calistir', variant='primary')
                    if ornekler:
                        gr.Examples(ornekler, inp)
                with gr.Column():
                    out = gr.Image(label='Sonuc')
                    info = gr.Markdown()
                    tab = gr.Dataframe(headers=['sinif', 'FUSED-Net skoru', 'DINOv2 olasiligi', 'birlesik skor'])
                    gal = gr.Gallery(label='Bulunan siniflarin resmi sablonu', columns=6, height=140)
            btn.click(tespit, [inp, mode, w, thr], [out, tab, info, gal])
        with gr.Tab('2. Yeni sinif ogret'):
            gr.Markdown('Modelin hic gormedigi bir tabela turu icin 1-5 kirpinti ve/veya resmi sablon yukle. '
                        'Tanima saniyeler icinde guncellenir; ag yeniden egitilmez. Yalniz sablon = sifir atis.')
            nm = gr.Textbox(label='Sinif adi (or. yaya_gecidi)')
            fl = gr.File(file_count='multiple', file_types=['image'], label='Ornek kirpintilar (1-5)')
            tp = gr.Image(type='filepath', label='Resmi sablon (istege bagli, PNG)')
            with gr.Row():
                b2 = gr.Button('Ekle', variant='primary'); b3 = gr.Button('Eklenenleri sifirla')
            msg = gr.Markdown()
            b2.click(ogret, [nm, fl, tp], msg); b3.click(sifirla, None, msg)
        with gr.Tab('3. Sonuclar'):
            gr.Markdown(results_md)
        with gr.Tab('4. Canli kamera'):
            gr.Markdown('Kameraya izin verip akisi baslatin (tarayicida `http://localhost:7860` veya '
                        '`http://127.0.0.1:7860` adresini kullanin).')
            with gr.Row():
                with gr.Column():
                    cam_inp = gr.Image(sources=['webcam'], streaming=True, type='pil', label='Canli Kamera')
                    cam_mode = gr.Radio(MOD, value=MOD[0], label='Mod')
                    cam_w = gr.Slider(0, 1, 0.5, step=0.05, label='w (DINOv2 agirligi)')
                    cam_thr = gr.Slider(0, 1, 0.3, step=0.05, label='Guven esigi')
                with gr.Column():
                    cam_out = gr.Image(type='pil', label='Canli Tespit Sonucu')
                    cam_info = gr.Textbox(label='Sure ve Tespit Bilgisi', interactive=False)
            cam_inp.stream(canli_tespit, [cam_inp, cam_mode, cam_w, cam_thr], [cam_out, cam_info],
                           stream_every=0.25, show_progress='hidden')
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', required=True)
    ap.add_argument('--shot', type=int, default=10, choices=[1, 3, 5, 10])
    ap.add_argument('--backbone', default='base', choices=['small', 'base', 'large'])
    ap.add_argument('--share', action='store_true'); ap.add_argument('--port', type=int, default=7860)
    a = ap.parse_args()
    pipe = Pipeline(a)
    od = os.path.join(a.assets, 'ornekler')
    ornekler = [[os.path.join(od, f)] for f in sorted(os.listdir(od))] if os.path.isdir(od) else []
    rp = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sonuclar.md')
    results_md = open(rp, encoding='utf-8').read() if os.path.exists(rp) else ''
    build_ui(pipe, ornekler, results_md).launch(share=a.share, server_name='127.0.0.1', server_port=a.port)


if __name__ == '__main__':
    main()
