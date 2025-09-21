# PEFT for Multimodal Emotion Recognition

This Project contains the implementation **"PEFT for Multi-Modal Emotion Recognition"**. It provides an end-to-end PyTorch pipeline to train and evaluate multimodal (text, audio, video) emotion recognition models on the **MELD** dataset using **Parameter-Efficient Fine-Tuning (PEFT)**.

The core of this project is leveraging **Low-Rank Adaptation (LoRA)** to efficiently fine-tune powerful foundation models like RoBERTa, WavLM, and TimeSformer, achieving competitive performance while training less than 0.5% of the total parameters.

---

## Key Features

- **End-to-End Pipeline:** From raw MELD data to trained model.
- **Trimodal Input:** Fuses features from text, audio, and video for robust classification.
- **Parameter-Efficient:** Uses LoRA to adapt large models with minimal computational cost.
- **Modular Architecture:** Easily enable/disable modalities or swap out fusion heads.
- **Reproducible:** Includes a `conda` environment file and detailed steps to replicate results.

## Architecture Overview

The model architecture consists of three main stages:

1.  **Unimodal Encoders:** Each modality is processed by a dedicated foundation model adapted with LoRA:
    * **Text:** `roberta-large`
    * **Audio:** `wavlm-base-plus`
    * **Video:** `timesformer-base`
2.  **Gated Fusion:** The unimodal embeddings are passed through a gated reweighting mechanism to dynamically adjust the influence of each modality.
3.  **Cross-Modal Transformer:** A single LoRA-adapted BERT layer acts as a lightweight cross-modal transformer to fuse the features and produce the final classification.

---

## 📦 Setup and Installation

### 1. Prerequisites

-   Conda or Miniconda
-   `ffmpeg` (must be installed and accessible from your terminal)
-   An NVIDIA GPU with CUDA installed

### 2. Create Conda Environment

Create and activate the `meld_peft` environment using the provided file.

```bash
conda env create -f environment.yaml
conda activate meld_peft

### 3. Make sure the project files are in given format

MELD_PEFT/
├── data/
│   ├── raw/                    # Original MELD CSVs and MP4s
│   ├── cache/                  # Preprocessed modality features
│   │   ├── text_roberta/       # Tokenized text tensors (.pt)
│   │   ├── video_rgb16/        # 16-frame RGB video tensors
│   │   └── audio_wave16k/      # 16kHz FLAC audio files
│   └── processed/
│       ├── meld_v0.jsonl       # Index with only text
│       └── meld_v1.jsonl       # Final multimodal index
├── src/
│   ├── dataset/                # Preprocessing scripts + dataset class
│   │   ├── tokenize_text.py
│   │   ├── extract_wave.py
│   │   ├── clip_video.py
│   │   ├── build_index.py
│   │   ├── meld.py
│   │   └── utils_time.py
│   ├── models/                 # PEFT encoder wrappers & multimodal heads
│   │   ├── roberta_lora.py
│   │   ├── wavlm_lora.py
│   │   ├── timesformer_lora.py
│   │   ├── multimodal.py
│   │   ├── xmodal_deep.py
│   │   └── router.py
│   └── training/
│       └── train.py            # Training + evaluation pipeline
├── environment.yaml            # Full reproducible conda environment
└── readme.md

🔁 Data Preprocessing
The following steps transform raw MELD .csv and .mp4 files into preprocessed tensors used during training. Perform all steps while being in meld_peft Folder

Step 1️⃣: Tokenize Text with RoBERTa

python -m src/dataset/tokenize_text.py \
  --csv_dir data/raw/MELD \
  --out_dir data/cache/text_roberta \
  --model roberta-large \
  --max_len 128
Step 2️⃣: Build Initial Index (Text Only)

python -m src/dataset/build_index.py \
  --csv_dir data/raw/MELD \
  --text_dir data/cache/text_roberta \
  --out data/processed/meld_v0.jsonl
Step 3️⃣: Extract 16 RGB Video Frames per Utterance

python -m src/dataset/clip_video.py \
  --splits_root data/raw/MELD \
  --index data/processed/meld_v0.jsonl \
  --out_dir data/cache/video_rgb16 \
  --n_frames 16
Step 4️⃣: Extract Mono Audio (16kHz FLAC)

python -m src/dataset/extract_wave.py \
  --splits_root data/raw/MELD \
  --index data/processed/meld_v0.jsonl \
  --out_dir data/cache/audio_wave16k \
  --sr 16000
Step 5️⃣: Build Final Multimodal Index

python -m src/dataset/build_index.py \
  --csv_dir data/raw/MELD \
  --text_dir data/cache/text_roberta \
  --video_dir data/cache/video_rgb16 \
  --audio_dir data/cache/audio_wave16k \
  --out data/processed/meld_v1.jsonl
🚀 Training & Evaluation
All training is handled by src/training/train.py. You can toggle architectures and modalities via flags.

🔹 Default: TriModalConcat (LoRA on each encoder)

python -m src/training/train.py \
  --index data/processed/meld_v1.jsonl
🔹 TAF Router (Learned modality weights)

python -m src/training/train.py \
  --index data/processed/meld_v1.jsonl \
  --router
🔹 Deep Cross-Modal Transformer (XModalDeep - Week 4)

python -m src/training/train.py \
  --index data/processed/meld_v1.jsonl \
  --xtx
⚙️ Configurable Flags
Flag	Description
--no_text	Disable text modality
--no_audio	Disable audio modality
--no_video	Disable video modality
--router	Use TAF Router fusion
--xmodal	Use 1-layer cross-modal transformer
--xtx	Use deep cross-modal transformer (XModalDeep)
--w5	Use Graph LoRA + IA3-Mamba head (Week 5)
--txt_mode	Text encoder mode: baseline or lora
--aud_mode	Audio encoder mode: baseline or lora
--vid_mode	Video encoder mode: baseline or lora
--bs	Batch size (default: 8)
--epochs	Total training epochs (default: 20)
--patience	Early stopping patience (default: 3)
--accum	Gradient accumulation steps
--lr	Learning rate

🧪 Output
After training, the best checkpoint is saved as:

xmodal5.pt
The script will also print:

✅ Final test accuracy

📊 Weighted F1 score

📄 Detailed classification report

