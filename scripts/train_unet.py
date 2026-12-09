"""Train a U-Net on MARIDA-style patches. Run on a Colab/Kaggle GPU:

    pip install -r requirements-train.txt
    python scripts/train_unet.py --data /path/to/patches --epochs 30

Expects pairs  <name>.tif (image, all bands)  and  <name>_cl.tif (labels,
0 = unlabelled, 1..N = classes). Check this against the real MARIDA folder
layout and use its official train/val/test split for any reported benchmark.
NOT YET RUN: written without GPU or dataset access, so expect small fixes.
"""
import argparse
import glob
import os

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader, Dataset, random_split


class Patches(Dataset):
    def __init__(self, folder):
        self.files = sorted(f for f in glob.glob(os.path.join(folder, "**", "*.tif"), recursive=True)
                            if not f.endswith("_cl.tif"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with rasterio.open(self.files[i]) as s:
            x = np.nan_to_num(s.read().astype("float32"))
        with rasterio.open(self.files[i].replace(".tif", "_cl.tif")) as s:
            y = s.read(1).astype("int64") - 1  # unlabelled -> -1
        y[y < 0] = -100  # ignored by the loss
        return torch.from_numpy(x), torch.from_numpy(y)


def confusion(pred, true, n):
    m = true >= 0
    return torch.bincount(true[m] * n + pred[m], minlength=n * n).reshape(n, n)


def main(a):
    ds = Patches(a.data)
    n_val = max(1, int(0.2 * len(ds)))
    tr, va = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = smp.Unet("resnet34", encoder_weights=None, in_channels=a.bands, classes=a.classes).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
    best = 0.0
    for ep in range(a.epochs):
        net.train()
        for x, y in DataLoader(tr, batch_size=a.batch, shuffle=True):
            opt.zero_grad()
            loss = loss_fn(net(x.to(dev)), y.to(dev))
            loss.backward()
            opt.step()
        net.eval()
        cm = torch.zeros(a.classes, a.classes, dtype=torch.long)
        with torch.no_grad():
            for x, y in DataLoader(va, batch_size=a.batch):
                cm += confusion(net(x.to(dev)).argmax(1).cpu(), y, a.classes)
        tp = cm.diag().float()
        iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp(min=1)
        miou = iou.mean().item()
        print(f"epoch {ep + 1}: loss {loss.item():.3f}  mIoU {miou:.3f}")
        if miou > best:
            best = miou
            os.makedirs("weights", exist_ok=True)
            torch.save(net.state_dict(), "weights/unet_best.pt")
    print("per-class IoU (last epoch):", [round(v, 3) for v in iou.tolist()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--bands", type=int, default=11)
    p.add_argument("--classes", type=int, default=15)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    main(p.parse_args())
