"""Canli kamera (webcam) akisinda FUSED-Net + DINOv2 tabela tespiti (Gradio).

Kullanim (faz2/demo/.venv aktifken):
  python faz2/kod/kamera_demo.py
  python faz2/kod/kamera_demo.py --backbone large --thr 0.35

Acildiktan sonra tarayicida http://127.0.0.1:7860 adresini acin ve kameraya izin verin.
"""
import argparse
import os
import sys
import time

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_DIR = os.path.normpath(os.path.join(HERE, '..', 'demo'))
sys.path.insert(0, DEMO_DIR)
import app  # noqa: E402

MODLAR = [
    'Fuzyon (FUSED-Net sinifi + DINOv2 puani)',
    'Yalniz FUSED-Net',
    'DINOv2 sinifi (yeni siniflar dahil)',
]


def parse_args():
    ap = argparse.ArgumentParser(description='Canli kamera ile Turk trafik tabelasi tespiti (Gradio)')
    ap.add_argument('--assets', default=os.path.join(DEMO_DIR, 'assets'), help='assets klasoru yolu')
    ap.add_argument('--shot', type=int, default=10, help='FUSED-Net k-shot ayari')
    ap.add_argument('--backbone', default='base', choices=['small', 'base', 'large'], help='DINOv2 omurgasi')
    ap.add_argument('--port', type=int, default=7861, help='Gradio port numarasi')
    return ap.parse_args()


def main():
    args = parse_args()
    pipe = app.Pipeline(argparse.Namespace(assets=args.assets, shot=args.shot, backbone=args.backbone))

    def isle(img, mode, w, thr):
        if img is None:
            return None, 'Kamera bekleniyor...'
        t0 = time.time()
        dets, ms = pipe.run(img.convert('RGB'), None, mode, w, thr)
        toplam_ms = 1000.0 * (time.time() - t0)
        fps = 1000.0 / max(toplam_ms, 1.0)
        bilgi = (f"{len(dets)} tabela | Asama 1: {ms['asama1']:.0f} ms | "
                 f"Asama 2: {ms['asama2']:.0f} ms | Toplam: {toplam_ms:.0f} ms ({fps:.1f} FPS)")
        return app.ciz(img.convert('RGB'), dets), bilgi

    with gr.Blocks(title='Kekstra - Canli Kamera Demo') as ui:
        gr.Markdown('## Canli Kamera ile Turk Trafik Tabelasi Tespiti\n'
                    'Kameraya izin verip **Record** / kamera akisini baslatin.')
        with gr.Row():
            with gr.Column():
                inp = gr.Image(sources=['webcam'], streaming=True, type='pil', label='Canli Kamera')
                mode = gr.Radio(MODLAR, value=MODLAR[0], label='Mod')
                w = gr.Slider(0, 1, 0.5, step=0.05, label='w (DINOv2 agirligi)')
                thr = gr.Slider(0, 1, 0.3, step=0.05, label='Guven esigi')
            with gr.Column():
                out = gr.Image(type='pil', label='Tespit Sonucu')
                info = gr.Textbox(label='Sure ve Tespit Bilgisi', interactive=False)
        inp.stream(isle, inputs=[inp, mode, w, thr], outputs=[out, info],
                   stream_every=0.25, show_progress='hidden')

    ui.launch(server_name='127.0.0.1', server_port=args.port)


if __name__ == '__main__':
    main()
