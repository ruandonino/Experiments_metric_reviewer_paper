"""
Ponto de entrada do pipeline de dois estágios.
"""

from __future__ import annotations
import logging

from pipeline.alignment import run_alignment_stage
from pipeline.pairwise  import run_pairwise_stage
from pipeline.metrics   import compute_all_overlap_metrics

logger = logging.getLogger(__name__)


def run_pipeline(
    comments_gen:    list[str],
    comments_real:   list[str],
    technique:       str,
    temperature:     float,
    evaluation_type: str = "normativo",
    few_shot_path:   str = "data/few_shot_examples.json",
    seed:            int = 42,
) -> dict:
    """
    Executa o pipeline completo de avaliação.

    Parameters
    ----------
    comments_gen   : comentários produzidos pelo sistema de IA
    comments_real  : comentários da revisão humana (padrão-ouro)
    technique      : "RB" | "CoT" | "FS"
    temperature    : temperatura dos modelos juízes
    evaluation_type: "normativo" | "semantico"
    few_shot_path  : caminho para os exemplos anotados (usado por FS)
    seed           : semente para as permutações aleatórias

    Returns
    -------
    dict com chaves:
        validated_alignments, recall, precision, pseudo_jaccard
    """
    logger.info(
        "[pipeline] técnica=%s | temp=%.1f | tipo=%s | gen=%d | real=%d",
        technique, temperature, evaluation_type,
        len(comments_gen), len(comments_real),
    )

    candidates = run_alignment_stage(
        comments_gen=comments_gen,
        comments_real=comments_real,
        technique=technique,
        temperature=temperature,
        evaluation_type=evaluation_type,
        few_shot_path=few_shot_path,
        seed=seed,
    )

    validated = run_pairwise_stage(
        comments_gen=comments_gen,
        comments_real=comments_real,
        candidate_pairs=candidates,
        technique=technique,
        temperature=temperature,
        evaluation_type=evaluation_type,
        few_shot_path=few_shot_path,
    )

    metrics = compute_all_overlap_metrics(
        validated=validated,
        n_gen=len(comments_gen),
        n_real=len(comments_real),
    )

    return {
        "validated_alignments": sorted(validated),
        **metrics,
    }