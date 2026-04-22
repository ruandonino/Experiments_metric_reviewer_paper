import pytest
import numpy as np
from pipeline.metrics import (
    jaccard_sets,
    compute_scr,
    compute_cv,
    compute_acc,
    compute_recall,
    compute_precision,
    compute_pseudo_jaccard,
    wilcoxon_test,
    vargha_delaney_a12
)

def test_jaccard_sets():
    assert jaccard_sets(set(), set()) == 1.0
    assert jaccard_sets({1, 2}, {2, 3}) == 1 / 3
    assert jaccard_sets({1}, {2}) == 0.0
    assert jaccard_sets({1, 2}, {1, 2}) == 1.0

def test_compute_scr():
    # SCR = média de Jaccard(A_ref, A_r) para r = 2..R
    # alignments[0] is A_ref
    alignments = [
        {1, 2}, # A_ref
        {1},    # A_1 (Jaccard = 0.5)
        {1, 2, 3} # A_2 (Jaccard = 2/3)
    ]
    expected = (0.5 + 2/3) / 2
    assert compute_scr(alignments) == pytest.approx(expected)
    assert compute_scr([{1}]) == 1.0

def test_compute_cv():
    assert compute_cv([1, 1, 1]) == 0.0
    assert compute_cv([0, 0, 0]) == 0.0
    # CV = std / mean
    values = [1, 2, 3]
    mean = 2.0
    std = np.std(values, ddof=1)
    assert compute_cv(values) == pytest.approx(std / mean)

def test_compute_acc():
    # Acc = (1/R) Σ |A_r*| / N_r
    ground_truth = {1, 2, 3}
    alignments_per_rep = [
        {1, 4}, # |A_r*| = 1, N_r = 2 -> 0.5
        {1, 2, 5} # |A_r*| = 2, N_r = 3 -> 0.666
    ]
    n_pairs_per_rep = [2, 3]
    expected = (1/2 + 2/3) / 2
    assert compute_acc(alignments_per_rep, ground_truth, n_pairs_per_rep) == pytest.approx(expected)

def test_compute_recall():
    # Recall = |comentários reais cobertos| / |C_real|
    validated = {(0, 1), (1, 1), (2, 3)} # real indices: 1, 1, 3 -> {1, 3}
    assert compute_recall(validated, 4) == 0.5
    assert compute_recall(set(), 4) == 0.0
    assert compute_recall(validated, 0) == 0.0

def test_compute_precision():
    # Precisão = |comentários gerados cobertos| / |C_gen|
    validated = {(0, 1), (0, 2), (2, 3)} # gen indices: 0, 0, 2 -> {0, 2}
    assert compute_precision(validated, 4) == 0.5
    assert compute_precision(set(), 4) == 0.0
    assert compute_precision(validated, 0) == 0.0

def test_compute_pseudo_jaccard():
    # I = (cov_gen + cov_real) / 2
    # Pseudo-Jaccard = I / (|C_gen| + |C_real| - I)
    validated = {(0, 1), (2, 3)} # cov_gen = 2, cov_real = 2
    n_gen = 4
    n_real = 4
    I = 2.0
    expected = 2.0 / (4 + 4 - 2.0) # 2/6 = 1/3
    assert compute_pseudo_jaccard(validated, n_gen, n_real) == pytest.approx(expected)
    assert compute_pseudo_jaccard(set(), 4, 4) == 0.0

def test_wilcoxon_test():
    scores_ai = [0.8, 0.9, 0.7]
    scores_human = [0.7, 0.8, 0.6]
    result = wilcoxon_test(scores_ai, scores_human)
    assert "statistic" in result
    assert "p_value" in result
    assert "reject_h0" in result
    
    # Test identical
    result = wilcoxon_test([0.5, 0.5], [0.5, 0.5])
    assert result["p_value"] == 1.0
    assert result["reject_h0"] == False

def test_vargha_delaney_a12():
    # Â₁₂ = P(multi > single) + 0.5 · P(multi = single)
    multi = [1, 2, 3]
    single = [0, 2, 4]
    # 1 > 0 (True)
    # 2 > 2 (False), 2 = 2 (True)
    # 3 > 4 (False)
    # Count = 1 + 0.5 = 1.5
    # A12 = 1.5 / 3 = 0.5
    assert vargha_delaney_a12(multi, single) == 0.5
    
    multi = [1, 2, 3]
    single = [0, 1, 2]
    # 1 > 0, 2 > 1, 3 > 2 -> All True
    assert vargha_delaney_a12(multi, single) == 1.0

def test_compute_all_overlap_metrics():
    from pipeline.metrics import compute_all_overlap_metrics
    validated = {(0, 0)}
    res = compute_all_overlap_metrics(validated, 1, 1)
    assert res["recall"] == 1.0
    assert res["precision"] == 1.0
    assert res["pseudo_jaccard"] == 1.0

def test_full_statistical_report():
    from pipeline.metrics import full_statistical_report
    res = full_statistical_report([0.8, 0.9], [0.7, 0.8], "Acc")
    assert res["metric"] == "Acc"
    assert "wilcoxon" in res
    assert "a12" in res
    assert res["n_samples"] == 2
