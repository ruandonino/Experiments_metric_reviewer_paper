"""
Cálculo de todas as métricas dos experimentos:
  SCR, CV, Acc  →  Experimento Preliminar
  Recall, Precisão, Pseudo-Jaccard  →  Experimentos 2 e 3
  Wilcoxon + Â₁₂  →  Protocolo Estatístico
"""

from __future__ import annotations
from typing import Sequence

import numpy as np
from scipy import stats


# ═══════════════════════════════════════════════════════════════════════════════
# Preliminar
# ═══════════════════════════════════════════════════════════════════════════════

def jaccard_sets(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union)


def compute_scr(alignments: list[set]) -> float:
    """SCR = média de Jaccard(A_ref, A_r) para r = 2..R."""
    if len(alignments) < 2:
        return 1.0
    a_ref = alignments[0]
    return sum(jaccard_sets(a_ref, ar) for ar in alignments[1:]) / (len(alignments) - 1)


def compute_cv(values: Sequence[float]) -> float:
    """CV = std_amostral / média. Retorna 0 se média = 0."""
    arr = np.array(values, dtype=float)
    mean = arr.mean()
    return 0.0 if mean == 0 else float(arr.std(ddof=1) / mean)


def compute_acc(
    alignments_per_rep: list[set],
    ground_truth: set,
    n_pairs_per_rep: list[int],
) -> float:
    """Acc = (1/R) Σ |A_r*| / N_r."""
    R = len(alignments_per_rep)
    total = sum(
        len(ar & ground_truth) / n if n > 0 else 0.0
        for ar, n in zip(alignments_per_rep, n_pairs_per_rep)
    )
    return total / R


# ═══════════════════════════════════════════════════════════════════════════════
# Interseção Direcional (Exp. 2 e 3)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_recall(
    validated: set[tuple[int, int]],
    n_real: int,
) -> float:
    """Recall = |comentários reais cobertos| / |C_real|."""
    if n_real == 0:
        return 0.0
    return len({ri for (_, ri) in validated}) / n_real


def compute_precision(
    validated: set[tuple[int, int]],
    n_gen: int,
) -> float:
    """Precisão = |comentários gerados cobertos| / |C_gen|."""
    if n_gen == 0:
        return 0.0
    return len({gi for (gi, _) in validated}) / n_gen


def compute_pseudo_jaccard(
    validated: set[tuple[int, int]],
    n_gen: int,
    n_real: int,
) -> float:
    """Pseudo-Jaccard = I / (|C_gen| + |C_real| - I),  I = (prec_num + rec_num) / 2."""
    cov_gen  = len({gi for (gi, _) in validated})
    cov_real = len({ri for (_, ri) in validated})
    I = (cov_gen + cov_real) / 2
    denom = n_gen + n_real - I
    return I / denom if denom > 0 else 0.0


def compute_all_overlap_metrics(
    validated: set[tuple[int, int]],
    n_gen: int,
    n_real: int,
) -> dict[str, float]:
    return {
        "recall":         compute_recall(validated, n_real),
        "precision":      compute_precision(validated, n_gen),
        "pseudo_jaccard": compute_pseudo_jaccard(validated, n_gen, n_real),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Protocolo Estatístico
# ═══════════════════════════════════════════════════════════════════════════════

def wilcoxon_test(
    scores_ai: Sequence[float],
    scores_human: Sequence[float],
    alpha: float = 0.05,
) -> dict:
    diffs = np.array(scores_ai) - np.array(scores_human)
    if np.all(diffs == 0):
        return {"statistic": 0.0, "p_value": 1.0, "reject_h0": False}
    stat, p = stats.wilcoxon(diffs, alternative="two-sided")
    return {"statistic": float(stat), "p_value": float(p), "reject_h0": p < alpha}


def vargha_delaney_a12(
    scores_multi: Sequence[float],
    scores_single: Sequence[float],
) -> float:
    """Â₁₂ = P(multi > single) + 0.5 · P(multi = single)."""
    x, y = np.array(scores_multi, float), np.array(scores_single, float)
    n = len(x)
    return float((np.sum(x > y) + 0.5 * np.sum(x == y)) / n)


def full_statistical_report(
    scores_multi: Sequence[float],
    scores_single: Sequence[float],
    metric_name: str,
    alpha: float = 0.05,
) -> dict:
    w  = wilcoxon_test(scores_multi, scores_single, alpha)
    a12 = vargha_delaney_a12(scores_multi, scores_single)
    return {
        "metric":      metric_name,
        "wilcoxon":    w,
        "a12":         a12,
        "n_samples":   len(scores_multi),
        "mean_multi":  float(np.mean(scores_multi)),
        "mean_single": float(np.mean(scores_single)),
    }