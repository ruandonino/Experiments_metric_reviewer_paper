import json
import pytest
from unittest.mock import patch
from pipeline.prompts import (
    build_alignment_prompt,
    build_pairwise_prompt,
    _load_few_shot
)

@pytest.fixture
def mock_few_shot(tmp_path):
    data = [
        {"comment_gen": "IA 1", "comment_real": "Human 1", "similar": True, "level": "Alto"},
        {"comment_gen": "IA 2", "comment_real": "Human 2", "similar": False, "level": "Nenhum"},
    ]
    p = tmp_path / "few_shot.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return str(p)

def test_build_alignment_prompt_rb():
    prompt = build_alignment_prompt("IA text", "Human text", "RB", "normativo")
    assert len(prompt) == 2
    assert prompt[0]["role"] == "system"
    assert "Rubrica" in prompt[0]["content"]
    assert "IA text" in prompt[1]["content"]

def test_build_alignment_prompt_cot():
    prompt = build_alignment_prompt("IA text", "Human text", "CoT", "semantico")
    assert "Execute as etapas abaixo" in prompt[1]["content"]

def test_build_alignment_prompt_fs(mock_few_shot):
    prompt = build_alignment_prompt("IA text", "Human text", "FS", "normativo", few_shot_path=mock_few_shot)
    assert "Exemplos de calibração" in prompt[1]["content"]
    assert "IA 1" in prompt[1]["content"]

def test_build_pairwise_prompt_rb():
    prompt = build_pairwise_prompt("IA text", "Human text", "RB", "normativo")
    assert "Nível" in prompt[0]["content"]
    assert "Alto" in prompt[0]["content"]

def test_build_pairwise_prompt_cot():
    prompt = build_pairwise_prompt("IA text", "Human text", "CoT", "semantico")
    assert "Raciocine passo a passo" in prompt[1]["content"]

def test_build_pairwise_prompt_fs(mock_few_shot):
    prompt = build_pairwise_prompt("IA text", "Human text", "FS", "normativo", few_shot_path=mock_few_shot)
    assert "Exemplos de calibração" in prompt[1]["content"]

def test_invalid_technique():
    with pytest.raises(ValueError):
        build_alignment_prompt("a", "b", "INVALID")
