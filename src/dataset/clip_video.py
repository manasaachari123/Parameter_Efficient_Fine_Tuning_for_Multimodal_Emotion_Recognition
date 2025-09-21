#!/usr/bin/env python
# Decode the FULL utterance-level MP4, ensure 16 frames.

import argparse, pathlib, json, av, torch, numpy as np, pandas as pd
from tqdm import tqdm
from utils_time import linspace_idx
import cv2

# Construct the path to a video file based on split, dialogue ID, and utterance ID
def video_path(root, split, dia, utt):
    return root / f"{split}_splits" / f"dia{dia}_utt{utt}.mp4"

# Create a mapping from global utterance ID to (split, dataframe row)
def build_meta(root):
    meta = {}
    for split in ["train", "dev", "test"]:
        df = pd.read_csv(root / f"{split}_sent_emo.csv")
        for r in df.itertuples():
            gid = f"{split}__dia{r.Dialogue_ID}__utt{r.Utterance_ID}"  # unique utterance identifier
            meta[gid] = (split, r)  # store tuple of split and row
    return meta

def main(a):
    # Load utterance metadata index
    idx = [json.loads(l) for l in open(a.index)]
    
    # Build mapping from utterance ID to corresponding data
    meta = build_meta(pathlib.Path(a.splits_root))
    
    # Create output directory if not already present
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Process each utterance entry
    for m in tqdm(idx, desc="video"):
        gid = m["utt_id"]               # global utterance ID
        split, row = meta[gid]          # get data for current utterance

        # Get path to the MP4 video file
        src = video_path(pathlib.Path(a.splits_root), split,
                         row.Dialogue_ID, row.Utterance_ID)

        # ---------- decode full clip ----------
        container = av.open(str(src))  # open video file using PyAV
        frames = []

        # Decode each frame and resize to 224x224
        for f in container.decode(video=0):
            fr = f.to_ndarray(format="rgb24")        # convert to RGB numpy array
            fr = cv2.resize(fr, (224, 224),          # resize to 224×224
                           interpolation=cv2.INTER_AREA)
            frames.append(fr)
        T = len(frames)  # total number of decoded frames

        # Handle special cases to ensure exactly 16 frames
        if T == 0:  # corrupted or empty video → fill with black frames
            arr = np.zeros((16, 224, 224, 3), dtype="uint8")
        elif T < 16:  # pad with the last frame to reach 16
            pad = np.repeat(frames[-1][None], 16 - T, axis=0)
            arr = np.concatenate([frames, pad], axis=0)
        else:  # if more than 16, sample 16 evenly across the timeline
            arr = np.stack(frames)[linspace_idx(T, 16)]

        # Convert array to torch tensor in (T, C, H, W) format
        arr = arr.astype("uint8", copy=False)
        ten = torch.from_numpy(arr).permute(0, 3, 1, 2)  # (16, 3, 224, 224)

        # Save tensor to disk
        torch.save(ten, out / f"{gid}.pt")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    
    # Path to MELD data root folder
    p.add_argument("--splits_root", default="/u/student/2023/cs23mtech11022/meld_peft/data/raw/MELD")
    
    # Path to JSONL file listing utterance IDs
    p.add_argument("--index", default="/u/student/2023/cs23mtech11022/meld_peft/data/processed/meld_v0.jsonl")
    
    # Directory to save extracted video tensors
    p.add_argument("--out_dir", default="/u/student/2023/cs23mtech11022/meld_peft/data/cache/video_rgb16")
    
    # Number of frames to sample (default 16)
    p.add_argument("--n_frames", type=int, default=16)
    
    main(p.parse_args())
