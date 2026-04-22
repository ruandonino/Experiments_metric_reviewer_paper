import pytest
from unittest.mock import patch
from pipeline import run_pipeline

@patch("pipeline.run_alignment_stage")
@patch("pipeline.run_pairwise_stage")
def test_run_pipeline(mock_pairwise, mock_alignment):
    mock_alignment.return_value = {(0, 0), (1, 1)}
    mock_pairwise.return_value = {(0, 0)}
    
    comments_gen = ["G0", "G1"]
    comments_real = ["R0", "R1"]
    
    result = run_pipeline(
        comments_gen=comments_gen,
        comments_real=comments_real,
        technique="RB",
        temperature=0.0
    )
    
    assert "validated_alignments" in result
    assert result["validated_alignments"] == [(0, 0)]
    assert "recall" in result
    assert "precision" in result
    assert "pseudo_jaccard" in result
    
    # G0 covered, G1 not -> precision = 0.5
    # R0 covered, R1 not -> recall = 0.5
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
