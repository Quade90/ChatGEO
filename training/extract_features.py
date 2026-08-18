"""
CLIP CLS-token feature extraction, matching OSV-5M's frozen-backbone recipe
(transformers.CLIPVisionModel, raw pre-projection CLS token) -- same
approach as hybrid_model/extract_clip_cls.py, self-contained copy here.
Operates on an explicit (image_id, image_path) list rather than a single
directory, since our images now come from two different source trees
(own dataset + OSV-5M external shards).
"""
import argparse

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel

from config import CFG


class PathListDataset(Dataset):
    def __init__(self, image_ids, image_paths, processor):
        self.image_ids = image_ids
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        pixel_values = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        return pixel_values, self.image_ids[idx]


def extract(image_ids, image_paths, out_path, batch_size=128, num_workers=8):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}, extracting {len(image_ids)} images -> {out_path}")

    # local_files_only=True if you've vendored the backbone locally (see
    # config.py's BACKBONE_PATH comment) -- left off here since the default
    # points at the HF Hub repo ID, which needs a live download on first run.
    processor = CLIPImageProcessor.from_pretrained(CFG.BACKBONE_PATH)
    model = CLIPVisionModel.from_pretrained(CFG.BACKBONE_PATH).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ds = PathListDataset(image_ids, image_paths, processor)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                     pin_memory=(device == "cuda"))

    all_embeds, all_ids = [], []
    with torch.no_grad():
        for pixel_values, ids in tqdm(dl, desc=f"Extracting {out_path}"):
            pixel_values = pixel_values.to(device, non_blocking=True)
            out = model(pixel_values=pixel_values)
            cls = out.last_hidden_state[:, 0, :]
            all_embeds.append(cls.float().cpu().numpy())
            all_ids.extend(ids)

    embeds = np.concatenate(all_embeds, axis=0)
    np.savez(out_path, embeddings=embeds, image_ids=np.array(all_ids))
    print(f"Saved {embeds.shape} to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["combined", "test"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    if args.split == "combined":
        df = pd.read_csv("combined.csv", dtype={"image_id": str})
        extract(df["image_id"].tolist(), df["image_path"].tolist(), args.out,
                args.batch_size, args.num_workers)
    else:
        import os
        filenames = sorted(f for f in os.listdir(CFG.TEST_IMG_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))
        ids = filenames  # keep .jpg extension, matches sample_submission
        paths = [os.path.join(CFG.TEST_IMG_DIR, f) for f in filenames]
        extract(ids, paths, args.out, args.batch_size, args.num_workers)


if __name__ == "__main__":
    main()
