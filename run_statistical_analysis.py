"""
Protocolo Estatístico – Experimentos 2 e 3.

Para cada métrica m ∈ {Recall, Precisão, Pseudo-Jaccard}:
  1. Wilcoxon signed-rank bilateral  (α = 0.05)
  2. Â₁₂ Vargha-Delaney
"""

from __future__ import annotations
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from pipeline.metrics import full_statistical_report

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

METRICS = ["recall", "precision", "pseudo_jaccard"]
ALPHA   = 0.05


def _effect_label(a12: float) -> str:
    d = abs(a12 - 0.5)
    if d < 0.056: return "negligível"
    if d < 0.14:  return "pequeno"
    if d < 0.21:  return "médio"
    return "grande"


def analyse(results_path: str, experiment_label: str) -> pd.DataFrame:
    """
    Lê CSV com colunas [tcc_id, architecture, recall, precision, pseudo_jaccard]
    e executa Wilcoxon + Â₁₂ para cada métrica.
    """
    df = pd.read_csv(results_path).dropna(subset=METRICS)

    df_multi  = df[df["architecture"] == "multi"].set_index("tcc_id").sort_index()
    df_single = df[df["architecture"] == "single"].set_index("tcc_id").sort_index()

    common = df_multi.index.intersection(df_single.index)
    if common.empty:
        logger.warning(
            "[%s] Nenhum TCC com ambas as arquiteturas; análise impossível.",
            experiment_label,
        )
        return pd.DataFrame()

    df_multi  = df_multi.loc[common]
    df_single = df_single.loc[common]
    logger.info("[%s] n=%d pares de TCCs", experiment_label, len(common))

    rows = []
    for metric in METRICS:
        sm = df_multi[metric].tolist()
        ss = df_