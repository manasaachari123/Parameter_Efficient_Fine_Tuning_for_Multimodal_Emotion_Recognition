#!/usr/bin/env python
# Create meld_v0 / v1 jsonl indices with unique gid keys.

import argparse, pathlib, json, hashlib, pandas as pd, ujson
from tqdm import tqdm

# Compute SHA1 checksum for a given file path
def sha1(fp):
    h = hashlib.sha1()
    with open(fp, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):  # Read in chunks of 8KB
            h.update(chunk)
    return h.hexdigest()  # Return hex digest of hash

# Generate a global utterance ID from split, Dialogue_ID, and Utterance_ID
def make_gid(split, row):
    return f"{split}__dia{row.Dialogue_ID}__utt{row.Utterance_ID}"

def main(a):
    csv_dir = pathlib.Path(a.csv_dir)  # Path to the CSV directory
    out_f = open(a.out, "w", encoding="utf-8")  # Open output .jsonl file for writing

    # Process each data split
    for split in ["train", "dev", "test"]:
        # Load the corresponding split CSV file
        df = pd.read_csv(csv_dir / f"{split}_sent_emo.csv")

        # Iterate over each utterance row in the dataframe
        for r in tqdm(df.itertuples(), total=len(df), desc=f"index {split}"):
            gid = make_gid(split, r)  # Create unique global utterance ID

            # Construct JSON object for the utterance
            j = {
                "utt_id": gid,
                "split": split,
                "dialogue_id": int(r.Dialogue_ID),
                "utt_idx": int(r.Utterance_ID),
                "speaker": r.Speaker,
                "emotion": r.Emotion,
                "input_ids": f"{a.text_dir}/{gid}.pt"  # Path to tokenized text tensor
            }

            # Optionally add video tensor path
            if a.video_dir:
                j["video"] = f"{a.video_dir}/{gid}.pt"

            # Optionally add audio file path
            if a.audio_dir:
                j["audio"] = f"{a.audio_dir}/{gid}.flac"

            # Compute SHA1 hashes for available files (text, video, audio)
            j["sha1"] = {
                k: sha1(v) for k, v in
                [(k, j[k]) for k in ["input_ids", "video", "audio"] if k in j]
            }

            # Write the JSON object to the output file as a JSON line
            out_f.write(ujson.dumps(j) + "\n")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # Path to MELD CSVs (train/dev/test)
    p.add_argument("--csv_dir", default="/u/student/2023/cs23mtech11022/meld_peft/data/raw/MELD")
    
    # Path to tokenized text tensor directory
    p.add_argument("--text_dir", default="/u/student/2023/cs23mtech11022/meld_peft/data/cache/text_roberta")
    
    # Path to output JSONL file
    # p.add_argument("--out", default="/u/student/2023/cs23mtech11022/meld_peft/data/processed/meld_v0.jsonl")
    
    # Optional paths for video and audio data
    # p.add_argument("--video_dir")
    # p.add_argument("--audio_dir")
    p.add_argument("--out", default="/u/student/2023/cs23mtech11022/meld_peft/data/processed/meld_v1.jsonl")
    p.add_argument("--video_dir", default="/u/student/2023/cs23mtech11022/meld_peft/data/cache/video_rgb16")
    p.add_argument("--audio_dir", default="/u/student/2023/cs23mtech11022/meld_peft/data/cache/audio_wave16k")

    main(p.parse_args())
