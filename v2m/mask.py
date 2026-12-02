"""Remove keypoints on people (moving objects) before matching.

Person masks come from torchvision Mask R-CNN (ResNet-50 FPN v2, COCO; code
BSD-3, weights trained on COCO). The images are not modified: keypoints that
fall inside a (dilated) person mask are dropped from a copy of the hloc
feature file, which matching and SfM then use.
"""
from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np

log = logging.getLogger("v2m")
PERSON = 1  # COCO label id


def person_masks(image_dir: Path, names: list[str], mask_dir: Path, score_thr=0.5, dilate_px=8,
                 max_side=1333):
    import cv2
    import torch
    import torchvision

    mask_dir.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names if not (mask_dir / (n + ".png")).exists()]
    if not todo:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights="DEFAULT").eval().to(dev)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    frac = []
    with torch.no_grad():
        for n in todo:
            img = cv2.cvtColor(cv2.imread(str(image_dir / n)), cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            s = min(1.0, max_side / max(h, w))
            small = cv2.resize(img, (round(w * s), round(h * s))) if s < 1 else img
            x = torch.from_numpy(small).permute(2, 0, 1).float().div(255).to(dev)
            out = model([x])[0]
            keep = (out["labels"] == PERSON) & (out["scores"] >= score_thr)
            m = np.zeros(small.shape[:2], np.uint8)
            if keep.any():
                m = (out["masks"][keep, 0] > 0.5).any(0).cpu().numpy().astype(np.uint8)
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            m = cv2.dilate(m, kernel)
            frac.append(m.mean())
            cv2.imwrite(str(mask_dir / (n + ".png")), m * 255)
    log.info("person masks: %d images, mean masked area %.1f%%, max %.1f%%", len(todo),
             100 * np.mean(frac), 100 * np.max(frac))


def filter_features(feat_in: Path, feat_out: Path, names: list[str], mask_dir: Path) -> dict:
    """Copy feat_in to feat_out without the keypoints inside the masks."""
    import cv2

    kept, total = 0, 0
    with h5py.File(feat_in, "r") as fi, h5py.File(feat_out, "w") as fo:
        for n in names:
            g = fi[n]
            kp = g["keypoints"][()]
            m = cv2.imread(str(mask_dir / (n + ".png")), cv2.IMREAD_GRAYSCALE)
            xi = np.clip(np.round(kp[:, 0]).astype(int), 0, m.shape[1] - 1)
            yi = np.clip(np.round(kp[:, 1]).astype(int), 0, m.shape[0] - 1)
            ok = m[yi, xi] == 0
            kept += int(ok.sum())
            total += len(ok)
            go = fo.create_group(n)
            for k, ds in g.items():
                a = ds[()]
                if k == "descriptors":  # hloc stores (D, N)
                    a = a[:, ok]
                elif a.ndim >= 1 and a.shape[0] == len(ok):
                    a = a[ok]
                go.create_dataset(k, data=a)
            for k, v in g.attrs.items():
                go.attrs[k] = v
            for k, v in g["keypoints"].attrs.items():
                go["keypoints"].attrs[k] = v
    log.info("masking: kept %d of %d keypoints (%.1f%% removed)", kept, total, 100 * (1 - kept / max(total, 1)))
    return dict(keypoints_kept=kept, keypoints_total=total)
