"""Transcribe the Japanese FLEURS test set with Whisper models and score them by CER and speed.

Outputs (per model):
  results/per_utt_<model>.csv  - reference, hypothesis, edit counts, duration, processing time
  results/summary.csv          - one row per model (updated in place)
"""
import argparse
import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from transformers import pipeline

from textnorm import cer_counts, normalize

MODELS = {
    "tiny": "openai/whisper-tiny",
    "base": "openai/whisper-base",
    "small": "openai/whisper-small",
    "medium": "openai/whisper-medium",
    "large-v3-turbo": "openai/whisper-large-v3-turbo",
}


def load_fleurs_ja(limit=None):
    try:
        ds = load_dataset("google/fleurs", "ja_jp", split="test")
    except Exception:  # newer `datasets` without loading scripts: use the auto-converted parquet
        ds = load_dataset("google/fleurs", "ja_jp", split="test", revision="refs/convert/parquet")
    ds = ds.cast_column("audio", Audio(decode=False))  # decode ourselves (avoids torchcodec issues)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def decode(audio):
    arr, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        import librosa
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    return arr, 16000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["tiny", "base", "small"], choices=list(MODELS))
    parser.add_argument("--limit", type=int, default=None, help="use only the first N test utterances")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device != "cpu" else torch.float32
    ds = load_fleurs_ja(args.limit)
    print(f"Loaded {len(ds)} test utterances; device={device}")

    out_dir = Path("results"); out_dir.mkdir(exist_ok=True)
    summary_path = out_dir / "summary.csv"
    summary = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    for name in args.models:
        asr = pipeline("automatic-speech-recognition", model=MODELS[name], torch_dtype=dtype, device=device)
        asr({"raw": np.zeros(16000, dtype=np.float32), "sampling_rate": 16000},
            generate_kwargs={"language": "japanese", "task": "transcribe"})  # warm-up
        rows = []
        for ex in ds:
            arr, sr = decode(ex["audio"])
            if device != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            hyp = asr({"raw": arr, "sampling_rate": sr},
                      generate_kwargs={"language": "japanese", "task": "transcribe"})["text"]
            if device != "cpu":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            ref = ex["raw_transcription"]
            rn, hn = normalize(ref), normalize(hyp)
            s, d, i, n = cer_counts(rn, hn)
            rows.append({"id": ex["id"], "ref": ref, "hyp": hyp, "ref_norm": rn, "hyp_norm": hn,
                         "S": s, "D": d, "I": i, "N": n, "duration_s": len(arr) / sr, "proc_s": elapsed})
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"per_utt_{name}.csv", index=False)

        N = df["N"].sum()
        row = {"model": name, "utterances": len(df),
               "CER": round((df["S"].sum() + df["D"].sum() + df["I"].sum()) / N, 4),
               "sub_rate": round(df["S"].sum() / N, 4), "del_rate": round(df["D"].sum() / N, 4),
               "ins_rate": round(df["I"].sum() / N, 4),
               "RTF": round(df["proc_s"].sum() / df["duration_s"].sum(), 4),
               "device": torch.cuda.get_device_name(0) if device != "cpu" else "cpu"}
        if "model" in summary.columns:
            summary = summary[summary["model"] != name]
        summary = pd.concat([summary, pd.DataFrame([row])], ignore_index=True)
        summary.to_csv(summary_path, index=False)
        print(row)
        del asr
        if device != "cpu":
            torch.cuda.empty_cache()

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
