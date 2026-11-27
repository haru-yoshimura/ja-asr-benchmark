"""Japanese text normalization, character error rate (CER) and per-script error breakdown.

No external dependencies, so the metric code can be tested and reused anywhere.
"""
import re
import unicodedata

# Punctuation and symbols that ASR systems output inconsistently; removed before scoring.
_PUNCT = re.compile(r"[\s、。，．,.!?！？・「」『』（）()\[\]【】〜~…‥:：;；\"'“”‘’ー－―-]")


def normalize(text: str, keep_choon: bool = True) -> str:
    """NFKC (full-width -> half-width digits/letters), lowercase, drop punctuation and spaces.

    The long-vowel mark 'ー' is kept by default because it is part of katakana words.
    """
    t = unicodedata.normalize("NFKC", text).lower()
    if keep_choon:
        t = t.replace("ー", "")  # protect
    t = _PUNCT.sub("", t)
    return t.replace("", "ー")


def char_type(ch: str) -> str:
    code = ord(ch)
    if 0x3040 <= code <= 0x309F:
        return "hiragana"
    if 0x30A0 <= code <= 0x30FF or 0x31F0 <= code <= 0x31FF:
        return "katakana"
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or ch in "々〆":
        return "kanji"
    if ch.isdigit():
        return "digit"
    if ch.isascii() and ch.isalpha():
        return "latin"
    return "other"


def align(ref: str, hyp: str):
    """Levenshtein alignment. Returns a list of (op, ref_char, hyp_char), op in {=, S, D, I}."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    return ops[::-1]


def cer_counts(ref: str, hyp: str):
    """Return (substitutions, deletions, insertions, reference length)."""
    ops = align(ref, hyp)
    s = sum(o == "S" for o, _, _ in ops)
    d = sum(o == "D" for o, _, _ in ops)
    i = sum(o == "I" for o, _, _ in ops)
    return s, d, i, len(ref)


def errors_by_script(ref: str, hyp: str):
    """Count reference characters and errors (S + D) per script type of the reference character."""
    totals, errors = {}, {}
    for op, r, _ in align(ref, hyp):
        if op == "I":
            continue
        t = char_type(r)
        totals[t] = totals.get(t, 0) + 1
        if op in ("S", "D"):
            errors[t] = errors.get(t, 0) + 1
    return totals, errors


if __name__ == "__main__":
    # Self-check
    assert normalize("東京都　ＡＢＣ、１２３。") == "東京都abc123"
    assert normalize("コーヒー！") == "コーヒー"
    assert cer_counts("きょうははれ", "きょうわはれ") == (1, 0, 0, 6)
    assert cer_counts("abc", "") == (0, 3, 0, 3)
    tot, err = errors_by_script("今日はコーヒー", "今日わコーヒ")
    assert tot == {"kanji": 2, "hiragana": 1, "katakana": 4} and err == {"hiragana": 1, "katakana": 1}, (tot, err)
    print("textnorm self-check passed")
