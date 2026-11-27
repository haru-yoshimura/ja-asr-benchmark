# Japanese ASR Benchmark

How well do Whisper speech-recognition models transcribe **Japanese**, and where exactly do they fail? This project scores five Whisper sizes on the Japanese test set of **FLEURS** by character error rate (CER) and speed, then breaks the errors down by writing system (kanji, hiragana, katakana, digits).

> Status: work in progress

## Why this project

Japanese is a hard case for speech recognition evaluation:

- There are no spaces, so word error rate does not work; **CER** is the standard metric.
- The same spoken word can be written correctly in several ways (今日 / きょう, 2026年 / 二〇二六年, コンピューター / コンピュータ). A plain CER counts these as errors even when a human would accept them.
- Katakana loanwords, numbers and proper nouns are where models (and human transcribers) disagree most.

Measuring this carefully is exactly the kind of judgment needed in speech-data annotation and ASR evaluation work.

## Data

[FLEURS](https://huggingface.co/datasets/google/fleurs) (Google), `ja_jp` test split: read Wikipedia sentences with human transcriptions. License: CC BY 4.0. Audio is downloaded at run time and is not stored in this repository.

## Method

| Step | Script | Output |
|---|---|---|
| 1. Transcribe + score | `scripts/evaluate_asr.py` | `results/per_utt_<model>.csv`, `results/summary.csv` |
| 2. Error analysis | `scripts/error_analysis.py` | `results/error_rate_by_script.csv/.png`, `top_substitutions_<model>.csv`, `worst_<model>.csv` |

- **Normalization** (`scripts/textnorm.py`): Unicode NFKC (full-width → half-width), lowercase, remove punctuation and spaces. The long-vowel mark ー is kept.
- **CER** = (substitutions + deletions + insertions) / reference characters, summed over the test set.
- **Speed**: real-time factor (RTF) = processing time / audio duration, batch size 1, same GPU for all models.
- **By script**: every reference character is aligned to the hypothesis (Levenshtein) and counted as correct or wrong by its script type.

## Results

_To be filled in after experiments._

| Model | CER | Substitutions | Deletions | Insertions | RTF |
|---|---|---|---|---|---|
| whisper-tiny | | | | | |
| whisper-base | | | | | |
| whisper-small | | | | | |
| whisper-medium | | | | | |
| whisper-large-v3-turbo | | | | | |

**Key findings**

- _TBD_

**Examples of errors** (reference → hypothesis)

- _TBD_

## Reproduce

Open `colab_pipeline.ipynb` in Google Colab (T4 GPU) and run the cells in order, or locally:

```bash
pip install -r requirements.txt
cd scripts
python textnorm.py                      # self-test of the metric code
python evaluate_asr.py --models tiny base small medium large-v3-turbo
python error_analysis.py --models tiny base small medium large-v3-turbo
```

## Limitations

- CER treats valid orthographic variants (kanji vs. kana, number formats) as errors; the script breakdown shows how much of the error comes from this.
- FLEURS is read speech; conversational speech, dialects and noisy audio will be harder.
- RTF depends on hardware; compare models only on the same machine.

## License

Code: MIT. Data: FLEURS, CC BY 4.0 (Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", 2022).
