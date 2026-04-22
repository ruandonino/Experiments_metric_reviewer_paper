import json
import pytest
from pathlib import Path
from pipeline.loader import (
    ReviewComment,
    load_review_json,
    extract_tcc_id,
    _extract_from_revisor_block,
    extract_comments,
    summary
)

@pytest.fixture
def sample_review_data():
    return {
        "metadata": {"tcc_id": "TCC_TEST_001"},
        "corpo_do_trabalho": {
            "introducao": {
                "revisor": [
                    {
                        "1": {
                            "observacao_normativa": ["Erro de ABNT", "Falta citação"],
                            "observacao_semantica": ["Argumento fraco"]
                        }
                    }
                ]
            },
            "metodologia": {
                "revisor": [
                    {
                        "1": {
                            "observacao_normativa": ["Metodologia confusa"],
                            "observacao_semantica": []
                        }
                    }
                ]
            }
        },
        "general": {
            "revisor": [
                {
                    "1": {
                        "observacao_normativa": ["Resumo incompleto"],
                        "observacao_semantica": ["Melhorar clareza"]
                    }
                }
            ]
        }
    }

def test_review_comment_init():
    comment = ReviewComment("Texto", "introducao", "normativo", "TCC_001")
    assert comment.text == "Texto"
    assert comment.section == "introducao"
    assert comment.comment_type == "normativo"
    assert comment.tcc_id == "TCC_001"

def test_extract_tcc_id(sample_review_data):
    assert extract_tcc_id(sample_review_data) == "TCC_TEST_001"
    assert extract_tcc_id({}) == "unknown"

def test_extract_from_revisor_block():
    revisor_list = [
        {
            "1": {
                "observacao_normativa": [" N1 ", ""],
                "observacao_semantica": [" S1 "]
            }
        }
    ]
    norm, sem = _extract_from_revisor_block(revisor_list, "sec1", "TCC1")
    assert len(norm) == 1
    assert norm[0].text == "N1"
    assert norm[0].section == "sec1"
    assert len(sem) == 1
    assert sem[0].text == "S1"

def test_extract_comments(sample_review_data):
    # WORK_SECTIONS includes introducao and metodologia
    norm, sem = extract_comments(sample_review_data, sections=["introducao", "metodologia"], include_general=True)
    
    # introducao: 2 norm, 1 sem
    # metodologia: 1 norm, 0 sem
    # general: 1 norm, 1 sem
    # Total: 4 norm, 2 sem
    assert len(norm) == 4
    assert len(sem) == 2
    
    # Check sections
    sections_norm = [c.section for c in norm]
    assert "introducao" in sections_norm
    assert "metodologia" in sections_norm
    assert "general" in sections_norm

def test_summary(sample_review_data):
    res = summary(sample_review_data)
    assert res["tcc_id"] == "TCC_TEST_001"
    assert res["total_normativo"] == 4
    assert res["total_semantico"] == 2
    assert res["total"] == 6
    assert "introducao" in res["por_secao"]
    assert res["por_secao"]["introducao"]["normativo"] == 2

def test_load_review_json(tmp_path, sample_review_data):
    p = tmp_path / "test.json"
    p.write_text(json.dumps(sample_review_data), encoding="utf-8")
    data = load_review_json(str(p))
    assert data == sample_review_data

def test_extract_comments_by_section(sample_review_data):
    from pipeline.loader import extract_comments_by_section
    res = extract_comments_by_section(sample_review_data, "normativo")
    assert "introducao" in res
    assert len(res["introducao"]) == 2
    assert res["introducao"][0] == "Erro de ABNT"

def test_load_pair(tmp_path, sample_review_data):
    from pipeline.loader import load_pair
    hp = tmp_path / "TCC_001_human.json"
    ap = tmp_path / "TCC_001_ai.json"
    hp.write_text(json.dumps(sample_review_data), encoding="utf-8")
    ap.write_text(json.dumps(sample_review_data), encoding="utf-8")
    
    res = load_pair(str(hp), str(ap))
    assert res["tcc_id"] == "TCC_TEST_001"
    assert len(res["human_normative"]) == 4
    assert len(res["ai_normative"]) == 4

def test_discover_pairs(tmp_path, sample_review_data):
    from pipeline.loader import discover_pairs
    hdir = tmp_path / "human"
    adir = tmp_path / "ai"
    hdir.mkdir()
    adir.mkdir()
    
    (hdir / "TCC_001_human.json").write_text(json.dumps(sample_review_data), encoding="utf-8")
    (adir / "TCC_001_ai.json").write_text(json.dumps(sample_review_data), encoding="utf-8")
    
    pairs = discover_pairs(str(hdir), str(adir))
    assert len(pairs) == 1
    assert pairs[0]["tcc_id"] == "TCC_TEST_001"

def test_load_experiment_inputs(tmp_path, sample_review_data):
    from pipeline.loader import load_experiment_inputs
    hp = tmp_path / "TCC_001_human.json"
    mp = tmp_path / "TCC_001_multi.json"
    sp = tmp_path / "TCC_001_single.json"
    hp.write_text(json.dumps(sample_review_data), encoding="utf-8")
    mp.write_text(json.dumps(sample_review_data), encoding="utf-8")
    sp.write_text(json.dumps(sample_review_data), encoding="utf-8")
    
    res = load_experiment_inputs(str(hp), str(mp), str(sp))
    assert res["tcc_id"] == "TCC_TEST_001"
    assert "multi_normative" in res
    assert "single_normative" in res

def test_discover_experiment_inputs(tmp_path, sample_review_data):
    from pipeline.loader import discover_experiment_inputs
    hdir = tmp_path / "human"
    mdir = tmp_path / "multi"
    sdir = tmp_path / "single"
    hdir.mkdir()
    mdir.mkdir()
    sdir.mkdir()
    
    (hdir / "TCC_001_human.json").write_text(json.dumps(sample_review_data), encoding="utf-8")
    (mdir / "TCC_001_multi.json").write_text(json.dumps(sample_review_data), encoding="utf-8")
    (sdir / "TCC_001_single.json").write_text(json.dumps(sample_review_data), encoding="utf-8")
    
    inputs = discover_experiment_inputs(str(hdir), str(mdir), str(sdir))
    assert len(inputs) == 1
    assert inputs[0]["tcc_id"] == "TCC_TEST_001"
