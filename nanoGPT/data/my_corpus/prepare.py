# # data/my_corpus/prepare.py
# # ממיר את כל קבצי ה-*.txt בתיקייה לטוקנים של GPT-2 (tiktoken),
# # ומייצר train.bin / val.bin + meta.pkl לשימוש ב-nanoGPT

# import os, glob, pickle, random, numpy as np
# import tiktoken  # GPT-2 BPE
# from pathlib import Path

# DATA_DIR = Path(__file__).parent
# TXT_FILES = sorted(glob.glob(str(DATA_DIR / "*.txt")))
# assert TXT_FILES, f"No .txt files found in {DATA_DIR}"

# # 1) איסוף הטקסטים וחיבורם
# texts = []
# for fp in TXT_FILES:
#     with open(fp, "r", encoding="utf-8") as f:
#         texts.append(f.read())
# all_text = "\n\n".join(texts)

# # 2) חלוקה ל-train/val (לדוגמה 90/10)
# #    לשמירה על סקיילינג אח"כ, אפשר להגדיל פה בקלות או להחליף בקבצים גדולים
# split = int(len(all_text) * 0.9)
# train_text = all_text[:split]
# val_text   = all_text[split:]

# # 3) טוקניזציה עם GPT-2 BPE (תואם לגדולים בהמשך)
# enc = tiktoken.get_encoding("gpt2")
# def encode(s: str):
#     return enc.encode_ordinary(s)  # ללא סופיקסים מיוחדים

# train_ids = np.array(encode(train_text), dtype=np.uint16)
# val_ids   = np.array(encode(val_text),   dtype=np.uint16)

# # 4) כתיבה לבינארי כפי שמקובל ב-nanoGPT
# out_train = DATA_DIR / "train.bin"
# out_val   = DATA_DIR / "val.bin"
# train_ids.tofile(out_train)
# val_ids.tofile(out_val)

# # 5) מטא-מידע: חשוב כדי ש-train.py יבין את ה-tokenizer וה-vocab
# meta = {
#     "vocab_size": enc.n_vocab,   # 50257 כיום
#     "encoder_name": "gpt2",
# }
# with open(DATA_DIR / "meta.pkl", "wb") as f:
#     pickle.dump(meta, f)

# print(f"Done. Wrote {out_train} ({len(train_ids)} tokens), {out_val} ({len(val_ids)} tokens)")
# print(f"meta.pkl saved with vocab_size={meta['vocab_size']} and encoder={meta['encoder_name']}")
# data/my_corpus/prepare.py
# Small/CPU-friendly data preparation for nanoGPT.
# - Loads all *.txt files into memory (simple but not memory efficient)
# - Concatenates them into a single string
# - Splits into train/val (90%/10%)
# - Tokenizes with GPT-2 BPE (tiktoken)
# - Saves uint16 token IDs to train.bin / val.bin
# - Saves meta.pkl with tokenizer info for train.py / sample.py
#
# Usage (Windows PowerShell):
#   py -3.12 data\my_corpus\prepare.py
#
# Notes:
# * GPT-2 vocab size (<= 50257) fits in uint16. If you switch to a larger
#   tokenizer (> 65535 tokens), use uint32 instead.
# * For huge corpora prefer a streamed version (no single all_text in RAM).

from pathlib import Path
import glob
import pickle
import numpy as np
import tiktoken

# Directory that contains your *.txt files
DATA_DIR = Path(__file__).parent

# Collect all .txt files in this directory
TXT_FILES = sorted(glob.glob(str(DATA_DIR / "*.txt")))
if not TXT_FILES:
    raise FileNotFoundError(f"No .txt files found in {DATA_DIR}")

# Read all files (UTF-8) and concatenate with double newlines as separators
texts = []
for fp in TXT_FILES:
    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
        texts.append(f.read())
all_text = "\n\n".join(texts)

# Simple 90/10 split by character index
split_idx = int(len(all_text) * 0.9)
train_text = all_text[:split_idx]
val_text   = all_text[split_idx:]

# GPT-2 BPE tokenizer (compatible with larger models later)
enc = tiktoken.get_encoding("gpt2")

def encode(s: str):
    """Encode text to token IDs without special tokens."""
    return enc.encode_ordinary(s)

# Convert to uint16 arrays (sufficient for GPT-2 vocab range)
train_ids = np.array(encode(train_text), dtype=np.uint16)
val_ids   = np.array(encode(val_text),   dtype=np.uint16)

# Write binary token files expected by nanoGPT (raw uint16 stream)
out_train = DATA_DIR / "train.bin"
out_val   = DATA_DIR / "val.bin"
train_ids.tofile(out_train)
val_ids.tofile(out_val)

# Save meta information so train.py knows tokenizer/vocab settings
# meta = {
#     "vocab_size": enc.n_vocab,   # e.g., 50257 for GPT-2
#     "encoder_name": "gpt2",
# }

meta = {
    "vocab_size": enc.n_vocab,
    "tokenizer": "gpt2",   # <<< חשוב
    "encoder_name": "gpt2",

}
with open(DATA_DIR / "meta.pkl", "wb") as f:
    pickle.dump(meta, f)

# Print a short summary
print(f"Found {len(TXT_FILES)} text files in {DATA_DIR}")
print(f"train.bin: {len(train_ids):,} tokens -> {out_train}")
print(f"val.bin:   {len(val_ids):,} tokens -> {out_val}")
print(f"meta.pkl saved with vocab_size={meta['vocab_size']} encoder={meta['encoder_name']}")
