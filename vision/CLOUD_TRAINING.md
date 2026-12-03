# Training the YOLO detector on a cloud GPU (step 5)

What gets trained: YOLOv8s at 1280 px, 60 epochs.
- **Training data**: 4500 synthetic frames.
- **Synthetic validation**: 500 synthetic frames.
- **The honest test**: 150 hand-corrected real frames (`real_val`).

Everything needed is in **`synth_ds.zip`** (2.3 GB): the dataset, `real_val/` and `vision/train.sh`.
`train.sh` does the rest:
1. checks the GPU
2. installs ultralytics
3. fixes the dataset paths
4. trains
5. evaluates on the real frames
6. packs the results into `results.tar.gz`

## 1. Rent a GPU
Any provider that gives you an SSH box with an NVIDIA GPU and PyTorch works. RunPod, Lambda and
Vast.ai are the simplest. (Google Colab works too, see the end.)

| GPU | Est. time for 60 epochs | Setting |
|---|---|---|
| A100 40/80 GB | ~1–1.5 h | default (`BATCH=16`) |
| A10 / L4 / RTX 4090 (24 GB) | ~2–3 h | default |
| T4 / 16 GB cards | ~4–5 h | `BATCH=8` |

The times are rough estimates; the first epoch tells you the real pace.

When creating the instance:
- **Image/template**: a PyTorch + CUDA 12 image (e.g. "RunPod PyTorch 2.x", or Lambda's default).
- **Disk**: at least **25 GB**: zip 2.3 GB + unzipped 2.3 GB + model runs.
- **SSH key**: add your public key (`cat ~/.ssh/id_ed25519.pub` on the Mac; create one with
  `ssh-keygen -t ed25519` if you don't have one).
- Note the SSH command it gives you, e.g. `ssh root@203.0.113.5 -p 22055`. Below, `HOST` and `PORT`
  stand for those two values.

## 2. Upload the zip (from the Mac, in the project folder)
```bash
cd "/Volumes/ssd_1/School/supa senior/CS440/final-project/image-segmenting"
rsync -avP -e "ssh -p PORT" synth_ds.zip root@HOST:~/
```
`rsync -P` shows progress and can **resume** if the connection drops: just run it again.
Plain `scp -P PORT synth_ds.zip root@HOST:~/` also works.

## 3. Run it on the GPU box
```bash
ssh root@HOST -p PORT
tmux new -s yolo                 # keeps training alive if your laptop disconnects
unzip -q synth_ds.zip            # (if unzip is missing: apt-get update && apt-get install -y unzip)

EPOCHS=1 bash vision/train.sh           # 5-minute dry run: checks GPU, paths, real_val eval and packaging
bash vision/train.sh 2>&1 | tee train_log.txt     # the real run (60 epochs)
```
- **Detach** from tmux with `Ctrl-b` then `d`. Reattach later with `tmux attach -t yolo`.
- **On a 16 GB GPU**: `BATCH=8 bash vision/train.sh ...`.
- **Short on time or money**: `EPOCHS=40 bash vision/train.sh ...`.

Look at the first lines of the dry run:
- `nvidia-smi` and `torch ... GPU ...` must show the GPU. If they don't, the template is wrong.
- The dry run ends with `DONE - download results.tar.gz`.

**What you'll see while it trains:** one line per epoch with losses and `mAP50` on the
*synthetic* val set. That number will look very good (often > 0.9) and isn't the one that matters.
The last step prints the **real_val** table: one row per class with `P R mAP50 mAP50-95`. That's
the honest score.

## 4. Bring the results back, then stop paying
```bash
# on the Mac, in the project folder
rsync -avP -e "ssh -p PORT" root@HOST:~/results.tar.gz .
tar xzf results.tar.gz
```
This gives you:
- `runs/detect/synth/weights/best.pt`: the model
- `runs/detect/synth/results.csv` and `*.png`: training curves
- `runs/detect/real_val/`: confusion matrix and PR curves on the real frames
- `real_val_metrics.txt`

**Then stop or terminate the instance in the provider's dashboard.** Most providers keep billing
a stopped instance's disk, and terminating ends all charges.

Tell Claude "results are in". It reads `real_val_metrics.txt` and the plots itself, reports mAP50
per class, draws detections on real frames, and decides whether a fine-tune with real frames is
needed (CLAUDE.md step 5 gate).

## Troubleshooting
| Symptom | Fix |
|---|---|
| `No NVIDIA GPU visible` / `torch cannot see the GPU` | Wrong image or a CPU instance: recreate with a PyTorch + CUDA template |
| `CUDA out of memory` | `BATCH=8` (or `BATCH=4`) |
| `DataLoader worker ... killed` / shared-memory errors | Edit `workers=8` → `workers=2` in `vision/train.sh` |
| Upload very slow | Normal for 2.3 GB on home upload (10–40 min). Keep `rsync -P` running; it resumes |
| Dataset path errors | Run from the folder that contains `synth_ds/` and `real_val/`; `train.sh` rewrites the paths every run |
| Laptop slept / SSH dropped | Training continues inside tmux: `ssh ...` then `tmux attach -t yolo` |
| Want to stop early | `Ctrl-c` in tmux. `best.pt` so far is in `runs/detect/synth/weights/`. Run the last two blocks of `train.sh` by hand (val + tar) |

## Google Colab (with disconnect protection)
When Colab disconnects, the VM and everything in `/content` are gone. The safety net is to have
**all checkpoints written to Google Drive** and to let `train.sh` **resume automatically**:
- With `PROJECT=/content/drive/MyDrive/cr_yolo`, YOLO saves `last.pt` (plus a copy every 5
  epochs) to Drive after every epoch.
- Re-running the same cells after a disconnect finds `last.pt` and continues from that epoch. At
  most one epoch is lost.
- Once training has finished, re-running skips straight to the real-frame evaluation.

**Setup, once:**
1. Upload `synth_ds.zip` to the top level of your Google Drive ("My Drive").
2. New notebook → Runtime → Change runtime type → **GPU**. A100 or L4 with Colab Pro is best; the
   free T4 is slow, so add `BATCH=8` below.

**Cell 1, run at the start of every session (also after a disconnect):**
```python
from google.colab import drive
drive.mount('/content/drive')
import os
if not os.path.exists('/content/synth_ds'):
    !cp /content/drive/MyDrive/synth_ds.zip /content/ && cd /content && unzip -q synth_ds.zip
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

**Cell 2, optional 5-minute dry run, first session only.** It writes to local disk, so it can't
mark the Drive run as finished:
```python
!cd /content && PROJECT=/content/dryrun EPOCHS=1 bash vision/train.sh 2>&1 | tail -25
```

**Cell 3, the real run, which also resumes after a disconnect:**
```python
!cd /content && PROJECT=/content/drive/MyDrive/cr_yolo BATCH=16 bash vision/train.sh 2>&1 | tee -a /content/drive/MyDrive/cr_yolo_log.txt
```

**If Colab disconnects:** reconnect (Runtime → Connect), run **Cell 1**, then **Cell 3** again.
It prints `Found .../last.pt -> resuming the interrupted run`. The log keeps growing in
`cr_yolo_log.txt` on Drive, so nothing printed is lost either.

**When it prints `DONE`:** download `MyDrive/cr_yolo/results.tar.gz` to the project folder on the
Mac and run `tar xzf results.tar.gz`, or just tell Claude it's on Drive and where.

**To make disconnects less likely:**
- Keep the Colab tab open, and keep the Mac awake: run `caffeinate -dims` in a Terminal and stop it
  with `Ctrl-c` when done. A sleeping laptop is the most common cause of disconnects.
- Free Colab sessions end after about 12 h at most, and sooner if idle. Pro is longer. Pro+ has
  "background execution", which keeps running with the tab closed.
- Don't start a second notebook on the same `PROJECT` folder while one is running.
- To start completely fresh, delete `MyDrive/cr_yolo/` first. Otherwise it resumes or skips.
