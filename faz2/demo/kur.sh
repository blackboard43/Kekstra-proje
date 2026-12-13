#!/usr/bin/env bash
# Demo kurulumu (Ubuntu 22.04/24.04, NVIDIA GPU, Python 3.10-3.12). Kullanim: bash kur.sh
set -e
cd "$(dirname "$0")"

echo "== On kontrol"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader \
  || echo "UYARI: nvidia-smi yok -> NVIDIA surucusu kurulu degil; demo CPU'da (yavas) calisir."
python3 --version
for p in python3-venv python3-dev build-essential git; do
  dpkg -s "$p" >/dev/null 2>&1 || MISSING="$MISSING $p"
done
if [ -n "$MISSING" ]; then
  echo "Eksik paketler:$MISSING -> kuruluyor (sudo sifresi istenebilir)"
  sudo apt-get update && sudo apt-get install -y $MISSING
fi

echo "== Python ortami"
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip wheel setuptools
# CUDA 12.4 derlemeli torch: NVIDIA surucusu >= 525 yeterli (CUDA toolkit kurmak GEREKMEZ)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.51" scikit-learn pillow numpy gradio opencv-python-headless

echo "== detectron2 (kaynaktan, ~10 dk)"
# Derleme sirasinda GPU gizlenir -> yalniz CPU uzantisi derlenir (sistemdeki nvcc/CUDA surum uyumsuzlugu derlemeyi bozmaz).
# Calisma aninda FUSED-Net (Faster R-CNN) GPU'da calisir: RoIAlign ve NMS torchvision op'lariyla yapilir.
CUDA_VISIBLE_DEVICES="" FORCE_CUDA=0 pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

python -c "import torch, detectron2; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| detectron2', detectron2.__version__)"
[ -f assets/models/fusednet_turk_10shot_rep0.pth ] || echo "HATIRLATMA: assets/models/ icine fusednet_turk_10shot_rep0.pth ve .yaml konmali (Drive fusednet_proj/turk/models/)."
echo "Kurulum tamam. Calistirma: . .venv/bin/activate && python app.py --assets assets --shot 10 --backbone base"
