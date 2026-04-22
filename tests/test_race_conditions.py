import pytest
import time
from unittest.mock import patch, MagicMock
from concurrent.futures import ThreadPoolExecutor
from pipeline.committee import _call_judge, run_committee_alignment

def test_call_judge_concurrent_safety():
    """
    Checks if _call_judge can be called concurrently without side effects.
    Even if it's not a 'race condition' in terms of data corruption (since it uses local variables),
    it validates that concurrent execution doesn't fail.
    """
    with patch("litellm.completion") as mock_completion:
        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"level": "Médio"}'
        mock_completion.return_value = mock_response
        
        # We use a small delay to simulate network
        def slow_completion(*args, **kwargs):
            time.sleep(0.1)
            return mock_response
        
        mock_completion.side_effect = slow_completion
        
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [
                executor.submit(_call_judge, "m", "ai", "h", "RB", 0.0, "normativo")
                for _ in range(5)
            ]
            results = [f.result() for f in futures]
        duration = time.time() - start_time
        
        assert all(r == "Médio" for r in results)
        # If they ran sequentially, it would take at least 5 * (0.1 + API_CALL_DELAY_SECONDS)
        # API_CALL_DELAY_SECONDS is 1.0. So sequential >= 5.5s.
        # Concurrent should be ~ 1.1s.
        assert duration < 2.0 

@patch("pipeline.committee.JUDGE_MODELS", ["M1", "M2"])
@patch("pipeline.committee.N_ALIGNMENT_ROUNDS", 1)
@patch("pipeline.committee.MIN_ROUNDS_TO_ADVANCE", 1)
@patch("pipeline.committee.API_CALL_DELAY_SECONDS", 0.01)
@patch("pipeline.committee.INTER_ROUND_DELAY_SECONDS", 0.01)
def test_run_committee_alignment_integrity():
    """
    Checks if the multi-threaded execution in run_committee_alignment 
    correctly aggregates results without losing data.
    """
    with patch("pipeline.committee._call_judge") as mock_call:
        # Alternating levels to ensure aggregation is working
        mock_call.side_effect = ["Médio", "Nenhum", "Alto", "Fraco"]
        
        comments_ai = ["AI1", "AI2"]
        comments_hum = ["H1"]
        # Total pairs = 2. Models = 2. Total calls = 4.
        
        result = run_committee_alignment(
            comments_ai, comments_hum, "RB", 0.0, "normativo", seed=42,
            n_rounds=1, min_rounds=1
        )
        
        # 2 pairs evaluated.
        # Pair (0,0): M1="Médio", M2="Nenhum" -> 1/2 models -> Not accepted if min_models=2 (default)
        # Pair (1,0): M1="Alto", M2="Fraco" -> 1/2 models
        
        # Wait, what is the default min_models? 
        # DEFAULT_MIN_MODELS_TO_VALIDATE = 2 (from config)
        
        assert result.total_pairs == 2
        assert result.total_api_calls == 4
        assert len(result.validated_pairs) == 0

@patch("pipeline.committee.JUDGE_MODELS", ["M1", "M2"])
@patch("pipeline.committee.API_CALL_DELAY_SECONDS", 0.01)
def test_run_committee_alignment_success_aggregation():
    with patch("pipeline.committee._call_judge") as mock_call:
        mock_call.side_effect = ["Médio", "Nenhum", "Alto", "Fraco"]
        
        comments_ai = ["AI1", "AI2"]
        comments_hum = ["H1"]
        
        result = run_committee_alignment(
            comments_ai, comments_hum, "RB", 0.0, "normativo", seed=42, 
            min_models=1, n_rounds=1, min_rounds=1
        )
        
        # Pair (0,0) has "Médio" -> Accepted
        # Pair (1,0) has "Alto" -> Accepted
        assert len(result.validated_pairs) == 2
        assert result.validated_indices == {(0, 0), (1, 0)}
