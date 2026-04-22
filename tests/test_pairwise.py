import pytest
from unittest.mock import patch, MagicMock
from pipeline.pairwise import run_pairwise_stage, _call_pairwise_judge, _majority_level

def test_majority_level():
    assert _majority_level(["Médio", "Médio", "Alto"]) == "Médio"
    assert _majority_level(["Alto", "Alto", "Médio"]) == "Alto"
    assert _majority_level(["Alto", None, None]) == "Alto"
    assert _majority_level([None, None]) is None

@patch("litellm.completion")
def test_call_pairwise_judge(mock_completion):
    mock_response = MagicMock()
    mock_response.choices[0].message.content = '{"level": "Médio"}'
    mock_completion.return_value = mock_response
    
    level = _call_pairwise_judge("model", [], 0.0)
    assert level == "Médio"

@patch("pipeline.pairwise.JUDGE_MODELS", ["M1", "M2", "M3"])
@patch("pipeline.pairwise.ACCEPTED_SIMILARITY", {"Médio", "Alto"})
@patch("pipeline.pairwise._call_pairwise_judge")
def test_run_pairwise_stage(mock_call):
    # Mock votes for two pairs
    # Pair (0, 0) -> Médio, Médio, Nenhum => Médio (Validated)
    # Pair (1, 1) -> Fraco, Fraco, Nenhum => Fraco (Discarded)
    mock_call.side_effect = ["Médio", "Médio", "Nenhum", "Fraco", "Fraco", "Nenhum"]
    
    comments_gen = ["G0", "G1"]
    comments_real = ["R0", "R1"]
    # Use a list to ensure predictable iteration order for the mock side_effect
    candidate_pairs = [(0, 0), (1, 1)]
    
    validated = run_pairwise_stage(comments_gen, comments_real, candidate_pairs, "RB", 0.0)
    assert validated == {(0, 0)}
