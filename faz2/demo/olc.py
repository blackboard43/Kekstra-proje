"""Demo olcum ve duman testi (arayuzsuz). Makaledeki uctan uca gecikme buradan alinir.

  python olc.py --assets assets --shot 10 --backbones base,large --reps 5 --out sonuclar_demo

Yaptiklari:
  1. Ortam bilgisi (GPU, surucu, torch, detectron2, Python).
  2. Her omurga icin: isinma + her ornek goruntude `reps` kez Fuzyon modu -> Asama 1 / Asama 2 / toplam ms (medyan),
     tespit sayisi, en yuksek GPU bellegi.
  3. Uc modun (Fuzyon, Yalniz FUSED-Net, DINOv2 sinifi) ciktisi: kutulu goruntuler + tespit json.
  4. "Yeni sinif ogret" duman testi: bir sablondan yeni sinif ekle, sure, sonra sifirla.
Cikti: <out>/olcum.json, <out>/OLCUM.md, <out>/gorseller/*.jpg, <out>/tespitler/*.json
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import app  # noqa: E402

MODES = ['Fuzyon (FUSED-Net sinifi + DINOv2 puani)', 'Yalniz FUSED-Net', 'DINOv2 sinifi (yeni siniflar dahil)']
KISA = {MODES[0]: 'fuzyon', MODES[1]: 'fusednet', MODES[2]: 'dinov2_sinif'}


def ortam():
    info = {'python': sys.version.split()[0], 'platform': platform.platform()}
    try:
        import torch
        info.update(torch=torch.__version__, cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda)
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
    except ImportError:
        pass
    try:
        import detectron2
        info['detectron2'] = detectron2.__version__
    except ImportError:
        info['detectron2'] = None
    try:
        info['nvidia_driver'] = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                               capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        info['nvidia_driver'] = None
    try:
        info['os'] = subprocess.run(['lsb_release', '-ds'], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        info['os'] = platform.system()
    return info


def gpu_peak(reset=False):
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        if reset:
            torch.cuda.reset_peak_memory_stats()
            return None
        return round(torch.cuda.max_memory_allocated() / 2**20)
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assets', default='assets'); ap.add_argument('--shot', type=int, default=10)
    ap.add_argument('--backbones', default='base,large'); ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--w', type=float, default=0.5); ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--out', default='sonuclar_demo')
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'gorseller'), exist_ok=True); os.makedirs(os.path.join(a.out, 'tespitler'), exist_ok=True)
    od = os.path.join(a.assets, 'ornekler')
    ornekler = sorted(f for f in os.listdir(od) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    rapor = {'ortam': ortam(), 'ayar': vars(a), 'omurgalar': {}}
    print(json.dumps(rapor['ortam'], ensure_ascii=False))

    for bb in a.backbones.split(','):
        t0 = time.time()
        pipe = app.Pipeline(argparse.Namespace(assets=a.assets, shot=a.shot, backbone=bb))
        kurulum_s = time.time() - t0
        ilk = Image.open(os.path.join(od, ornekler[0])).convert('RGB')
        for _ in range(2):  # isinma (CUDA cekirdekleri, onbellek)
            pipe.run(ilk, os.path.splitext(ornekler[0])[0], MODES[0], a.w, a.thr)
        gpu_peak(reset=True)
        satirlar = []
        for f in ornekler:
            img = Image.open(os.path.join(od, f)).convert('RGB'); name = os.path.splitext(f)[0]
            m1, m2 = [], []
            for _ in range(a.reps):
                dets, ms = pipe.run(img, name, MODES[0], a.w, a.thr)
                m1.append(ms['asama1']); m2.append(ms['asama2'])
            n_ham = len(pipe.det(img, name))
            satirlar.append(dict(goruntu=f, boyut=f'{img.width}x{img.height}', n_tespit=len(dets), n_kirpinti=n_ham,
                                 asama1_ms=round(statistics.median(m1), 1), asama2_ms=round(statistics.median(m2), 1),
                                 toplam_ms=round(statistics.median(m1) + statistics.median(m2), 1)))
            if bb == a.backbones.split(',')[0]:  # gorseller yalniz ilk omurga icin
                for mode in MODES:
                    d, _ = pipe.run(img, name, mode, a.w, a.thr)
                    app.ciz(img, d).save(os.path.join(a.out, 'gorseller', f'{name}_{KISA[mode]}.jpg'), quality=90)
                    json.dump([{k: (list(v) if k == 'bbox' else v) for k, v in x.items()} for x in d],
                              open(os.path.join(a.out, 'tespitler', f'{name}_{KISA[mode]}_{bb}.json'), 'w'),
                              ensure_ascii=False, indent=1)
        # yeni sinif duman testi
        yeni = None
        if pipe.templates:
            c0, p0 = sorted(pipe.templates.items())[0]
            t1 = time.time()
            n = pipe.rec.add_class('test_yeni_sinif', [], [Image.open(p0).convert('RGBA')])
            yeni = dict(kaynak_sablon=c0, eklenen_oznitelik=n, sure_s=round(time.time() - t1, 2),
                        sinif_sayisi_sonra=len(pipe.rec.labels))
            pipe.rec.reset()
            yeni['sinif_sayisi_sifirlama_sonrasi'] = len(pipe.rec.labels)
        ort = lambda k: round(statistics.mean(r[k] for r in satirlar), 1)
        rapor['omurgalar'][bb] = dict(kurulum_s=round(kurulum_s, 1), gpu_tepe_mb=gpu_peak(), goruntuler=satirlar,
                                      ortalama=dict(asama1_ms=ort('asama1_ms'), asama2_ms=ort('asama2_ms'),
                                                    toplam_ms=ort('toplam_ms'), kirpinti=ort('n_kirpinti')),
                                      yeni_sinif_testi=yeni)
        print(bb, rapor['omurgalar'][bb]['ortalama'])
        del pipe

    json.dump(rapor, open(os.path.join(a.out, 'olcum.json'), 'w'), ensure_ascii=False, indent=1)
    o = rapor['ortam']
    L = ['# Demo ölçümü', '', f"- GPU: {o.get('gpu')} ({o.get('gpu_mem_gb')} GB), sürücü {o.get('nvidia_driver')}",
         f"- OS: {o.get('os')} | Python {o.get('python')} | torch {o.get('torch')} (CUDA {o.get('torch_cuda')}) | "
         f"detectron2 {o.get('detectron2')}",
         f"- Ayar: {a.shot}-shot FUSED-Net, füzyon w = {a.w}, eşik {a.thr}, her görüntü {a.reps} tekrar (medyan), 2 ısınma turu hariç", '']
    for bb, r in rapor['omurgalar'].items():
        L += [f'## DINOv2-{bb}', '', f"Ortalama: Aşama 1 {r['ortalama']['asama1_ms']} ms, Aşama 2 {r['ortalama']['asama2_ms']} ms, "
              f"**toplam {r['ortalama']['toplam_ms']} ms/görüntü** (ort. {r['ortalama']['kirpinti']} kırpıntı). "
              f"GPU tepe bellek {r['gpu_tepe_mb']} MB, kurulum {r['kurulum_s']} s.", '',
              '| görüntü | boyut | kırpıntı | tespit (eşik üstü) | Aşama 1 ms | Aşama 2 ms | toplam ms |', '|---|---|---|---|---|---|---|']
        L += [f"| {x['goruntu']} | {x['boyut']} | {x['n_kirpinti']} | {x['n_tespit']} | {x['asama1_ms']} | {x['asama2_ms']} | {x['toplam_ms']} |"
              for x in r['goruntuler']]
        if r['yeni_sinif_testi']:
            y = r['yeni_sinif_testi']
            L += ['', f"Yeni sınıf testi: '{y['kaynak_sablon']}' şablonundan {y['eklenen_oznitelik']} öznitelik, "
                      f"{y['sure_s']} s; sınıf sayısı {y['sinif_sayisi_sonra']} → sıfırlama sonrası {y['sinif_sayisi_sifirlama_sonrasi']}."]
        L.append('')
    open(os.path.join(a.out, 'OLCUM.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('yazildi:', os.path.join(a.out, 'OLCUM.md'))


if __name__ == '__main__':
    main()
