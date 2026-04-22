"""
Estágio 2 – Avaliação Pareada (Pairwise Evaluation).

Para cada par candidato, o comitê classifica o nível de relacionamento.
Um alinhamento é validado se a maioria atribuir "Médio" ou "Alto".
"""

from __future__ import annotations
import json
import logging
from typing import Optional

import litellm

from config import JUDGE_MODELS, ACCEPTED_SIMILARITY
from pipeline.prompts import build_pairwise_prompt

logger = logging.getLogger(__name__)


def _call_pairwise_judge(
    model: str,
    messages: list[dict],
    temperature: float,
) -> Optional[str]:
    try:
        response = litellm.completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=128,
        )
        content = response.choices[0].message.content.strip()
        start = content.find("{")
        end   = content.rfind("}") + 1
        data  = json.loads(content[start:end])
        level = data.get("level", "Nenhum")
        return level if level in {"Nenhum", "Fraco", "Médio", "Alto"} else None
    except Exception as exc:
        logger.warning("[pairwise] %s falhou: %s", model, exc)
        return None


def _majority_level(votes: list[Optional[str]]) -> Optional[str]:
    valid = [v for v in votes if v is not None]
    return max(set(valid), key=valid.count) if valid else None


def run_pairwise_stage(
    comments_gen:    list[str],
    comments_real:   list[str],
    candidate_pairs: set[tuple[int, int]],
    technique:       str,
    temperature:     float,
    evaluation_type: str = "normativo",
    few_shot_path:   str = "data/few_shot_examples.json",
) -> set[tuple[int, int]]:
    """
    Avalia individualmente cada par candidato e retorna os pares validados.
    """
    validated: set[tuple[int, int]] = set()

    for gi, ri in candidate_pairs:
        messages = build_pairwise_prompt(
            comment_gen=comments_gen[gi],
            comment_real=comments_real[ri],
            technique=technique,
            evaluation_type=evaluation_type,
            few_shot_path=few_shot_path,
        )
        votes = [_call_pairwise_judge(m, messages, temperature) for m in JUDGE_MODELS]
        level = _majority_level(votes)

        if level in ACCEPTED_SIMILARITY:
            validated.add((gi, ri))
            logger.debug("  [pairwise] (%d,%d) validado → %s", gi, ri, level)
        else:
            logger.debug("  [pairwise] (%d,%d) descartado → %s", gi, ri, level)

    logger.info(
        "  [pairwise] %d/%d pares validados",
        len(validated), len(candidate_pairs),
    )
    return validated