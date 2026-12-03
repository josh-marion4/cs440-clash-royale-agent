#!/usr/bin/env bash
# Step 5: train the detector on a rented GPU (A100 / A10 class).
#
# On the Mac (from the project folder):
#   python vision/generate_synth.py --n 5000 --out synth_ds
#   zip -qr synth_ds.zip synth_ds real_val/images real_val/labels real_val/classes.txt vision/train.sh
#   scp synth_ds.zip <gpu-box>:~/
#
# On the GPU box:
#   unzip -q synth_ds.zip && bash vision/train.sh
#
# Then copy back results.tar.gz (weights, training curves, real_val metrics). Full guide: vision/CLOUD_TRAINING.md
# Options (env vars): EPOCHS=60 BATCH=16 (use BATCH=8 on a 16 GB GPU) MODEL=yolov8s.pt
#   IMGSZ=1280 (1024 on slow GPUs)
#   PROJECT=<dir>  where runs/checkpoints go (default runs/detect). On Colab point it at Google Drive,
#                  e.g. PROJECT=/content/drive/MyDrive/cr_yolo: last.pt is saved there every epoch, and
#                  re-running this script after a disconnect RESUMES from it automatically.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU visible - stop and check the instance"; exit 1; }
pip install -q "ultralytics>=8.3" || PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q "ultralytics>=8.3"  # PEP 668 images (Ubuntu 24.04)
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"

# data.yaml holds an absolute path from the Mac; point it at this machine.
python - <<'EOF'
from pathlib import Path
p = Path("synth_ds/data.yaml")
lines = p.read_text().splitlines()
lines[0] = f"path: {Path('synth_ds').resolve()}"
p.write_text("\n".join(lines) + "\n")
# real_val as a second dataset (val only) with the same class list
names = [l for l in lines if l.startswith("  ")]
Path("real_val/data.yaml").write_text(
    f"path: {Path('real_val').resolve()}\ntrain: images\nval: images\nnames:\n" + "\n".join(names) + "\n")
EOF

EPOCHS=${EPOCHS:-60}
BATCH=${BATCH:-16}
MODEL=${MODEL:-yolov8s.pt}
IMGSZ=${IMGSZ:-1280}          # 1024 trains ~1.5x faster on slow GPUs (T4/P100); small units get fewer pixels
PROJECT=${PROJECT:-runs/detect}
mkdir -p "$PROJECT"
LAST="$PROJECT/synth/weights/last.pt"
if [ -f "$LAST" ] && [ ! -f "$PROJECT/synth/.finished" ]; then
    echo "Found $LAST -> resuming the interrupted run"
    yolo detect train resume model="$LAST"
elif [ ! -f "$PROJECT/synth/.finished" ]; then
    yolo detect train data=synth_ds/data.yaml model=$MODEL imgsz=$IMGSZ epochs=$EPOCHS batch=$BATCH workers=8 \
         mosaic=0.5 fliplr=0.0 hsv_h=0.0 project="$PROJECT" name=synth exist_ok=True save_period=5
else
    echo "Training already finished in $PROJECT/synth - skipping to evaluation"
fi
touch "$PROJECT/synth/.finished"
# fliplr off: sprites are already mirrored in synthesis; hsv_h off: hue carries team colour

# The honest number: mAP on real frames (only meaningful once real_val labels are human-checked).
# Scored on the classes real_val labels (real_val/classes.txt, ids 0..N-1) only: synth-only classes after them
# (elixir_drop, id 17) are not hand-labelled in real_val, so their predictions are left out instead of counting
# as false positives.
NVAL=$(grep -c . real_val/classes.txt)
VAL_CLASSES="[$(seq 0 $((NVAL - 1)) | paste -sd, -)]"
yolo detect val data=real_val/data.yaml model="$PROJECT/synth/weights/best.pt" imgsz=$IMGSZ classes="$VAL_CLASSES" \
     project="$PROJECT" name=real_val exist_ok=True | tee "$PROJECT/real_val_metrics.txt"

# Everything to bring back to the Mac in one file
tar czf "$PROJECT/results.tar.gz" -C "$PROJECT" synth/weights/best.pt synth/results.csv \
    $(cd "$PROJECT" && ls synth/*.png) real_val real_val_metrics.txt
echo "DONE - download $PROJECT/results.tar.gz"
