import pytest
from unittest.mock import patch, MagicMock
from pipeline.alignment import run_alignment_stage, build_bulk_alignment_prompt, _call_bulk_alignment_judge

def test_build_bulk_alignment_prompt():
    comments_gen = ["G1", "G2"]
    comments_real = ["R1", "R2"]
    prompt = build_bulk_alignment_prompt(comments_gen, comments_real, "RB", "normativo")
    assert len(prompt) == 2
    assert "G1" in prompt[1]["content"]
    assert "R1" in prompt[1]["content"]

@patch("litellm.completion")
def test_call_bulk_alignment_judge(mock_completion):
    mock_response = MagicMock()
    mock_response.choices[0].message.content = '{"matches": [{"ai_idx": 0, "human_idx": 1}]}'
    mock_completion.return_value = mock_response
    
    pairs = _call_bulk_alignment_judge("model", [], 0.0)
    assert pairs == [(0, 1)]

@patch("pipeline.alignment.JUDGE_MODELS", ["mock-model"])
@patch("pipeline.alignment.N_ALIGNMENT_ROUNDS", 1)
@patch("pipeline.alignment.MIN_ROUNDS_TO_ADVANCE", 1)
@patch("pipeline.alignment._call_bulk_alignment_judge")
def test_run_alignment_stage(mock_call):
    # Mock return value for one round and one judge
    # Suppose G0 matches R1
    mock_call.return_value = [(0, 1)]
    
    comments_gen = ["G0", "G1"]
    comments_real = ["R0", "R1"]
    
    # We need to account for shuffling. 
    # If N_ALIGNMENT_ROUNDS=1 and MIN_ROUNDS_TO_ADVANCE=1, 
    # and the judge says (0,1) in the shuffled list, 
    # we need to know what the shuffled list was to map back to original.
    
    # To make it easy, I'll patch random.Random to not shuffle or shuffle predictably
    with patch("random.Random") as mock_rng:
        instance = mock_rng.return_value
        # No-op shuffle
        instance.shuffle.side_effect = lambda x: None
        
        candidates = run_alignment_stage(comments_gen, comments_real, "RB", 0.0, seed=42)
        
    assert candidates == {(0, 1)}

@patch("pipeline.alignment.N_ALIGNMENT_ROUNDS", 1)
@patch("pipeline.alignment.MIN_ROUNDS_TO_ADVANCE", 1)
@patch("pipeline.alignment.JUDGE_MODELS", ["M1"])
@patch("pipeline.alignment._call_bulk_alignment_judge")
def test_run_alignment_stage_empty(mock_call):
    assert run_alignment_stage([], ["R1"], "RB", 0.0) == set()
