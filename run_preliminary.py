"""
Experimento Preliminar – Consistência e Sensibilidade do Sistema de Avaliação.

Delineamento: 3 técnicas × 5 temperaturas × R=5 repetições = 75 execuções.
              Avaliação "Geral" (Normativos + Semânticos unificados).
Variáveis de resposta: SCR, CV (Recall / Precisão / PJ), Acc, Recall, Precisão e PJ.
"""

from __future__ import annotations
import json
import logging
import os
import random
from itertools import product
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import (
    FEW_SHOT_PATH,
    N_PRELIMINARY_PAPERS,
    N_REPETITIONS,
    PROMPTING_TECHNIQUES,
    RANDOM_SEED,
    RESULTS_DIR,
    TEMPERATURES,
    HUMAN_DIR,
    AI_DIR,
    REFERENCE_DIR, # <-- NOVA IMPORTAÇÃO
)

# Importações dos estágios e de TODAS as métricas
from pipeline.alignment import run_alignment_stage
from pipeline.pairwise import run_pairwise_stage
from pipeline.metrics import compute_scr, compute_cv, compute_acc, compute_all_overlap_metrics
from pipeline.loader import discover_pairs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)


# ── Amostragem dos TCCs ───────────────────────────────────────────────────────

def sample_pairs(all_pairs: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    k = min(n, len(all_pairs))
    selected = rng.sample(all_pairs, k)
    logger.info("TCCs selecionados: %s", [p["tcc_id"] for p in selected])
    return selected


# ── Execução de uma configuração (Com 5 Repetições) ───────────────────────────

def run_configuration(
    pairs: list[dict],
    technique: str,
    temperature: float,
    evaluation_type: str
) -> dict:
    """
    Executa R repetições dos 2 estágios do comitê LLM para uma configuração.
    Calcula métricas de Sobreposição (Recall, Prec, PJ), Estabilidade (SCR, CV) e Acurácia (Acc).
    """
    all_alignments:  list[set]   = []
    recalls, precisions, pj_vals = [], [], []
    n_pairs_per_rep: list[int]   = []

    # ── 1. CARREGAMENTO DO GABARITO DINÂMICO (Por TCC) ────────────────────────
    gt_union: set[tuple[str, int, int]] = set() # (tcc_id, ai_idx, human_idx)
    
    for pair in pairs:
        tcc_id = pair.get("tcc_id")
        # Procura um arquivo com o nome do TCC dentro do diretório de referências
        ref_file = os.path.join(REFERENCE_DIR, f"{tcc_id}.json")
        
        if os.path.exists(ref_file):
            with open(ref_file, "r", encoding="utf-8") as f:
                ref_data = json.load(f)
            
            # Suporta tanto se o JSON for um dicionário {tcc_id: [lista]} quanto uma lista direta [...]
            items = ref_data.get(tcc_id, []) if isinstance(ref_data, dict) else ref_data
            
            for item in items:
                if item.get("similarity") in ["Médio", "Alto"]:
                    gt_union.add((tcc_id, item["ai_idx"], item["human_idx"]))
        else:
            logger.warning("Gabarito para o TCC '%s' não encontrado em '%s'. Acc pode ser prejudicada.", tcc_id, ref_file)

    # ── 2. EXECUÇÃO DAS REPETIÇÕES ────────────────────────────────────────────
    for rep in range(N_REPETITIONS):
        seed_rep = RANDOM_SEED + rep

        rep_merged: set[tuple[str, int, int]] = set()
        rep_recalls, rep_prec, rep_pj = [], [], []
        rep_n = 0

        for pair in pairs:
            tcc_id = pair.get("tcc_id")
            
            # Concatenação das listas (Avaliação GERAL)
            if evaluation_type == "geral":
                ai_norm = pair.get("ai_normative", [])
                ai_sem  = pair.get("ai_semantic", pair.get("ai_semantic", []))
                hum_norm = pair.get("human_normative", [])
                hum_sem  = pair.get("human_semantic", pair.get("human_semantic", []))
                comments_gen = ai_norm + ai_sem
                comments_real = hum_norm + hum_sem
            else:
                comments_gen = pair.get(f"ai_{evaluation_type}", pair.get("ai_normative", []))
                comments_real = pair.get(f"human_{evaluation_type}", pair.get("human_normative", []))

            # Ignora TCCs sem comentários para evitar divisões por zero
            if not comments_gen or not comments_real:
                continue

            # Estágio 1: Lote Muitos-para-Muitos
            candidates = run_alignment_stage(
                comments_gen=comments_gen,
                comments_real=comments_real,
                technique=technique,
                temperature=temperature,
                evaluation_type=evaluation_type,
                few_shot_path=FEW_SHOT_PATH,
                seed=seed_rep
            )
            
            # Estágio 2: Pareado
            validated = run_pairwise_stage(
                comments_gen=comments_gen,
                comments_real=comments_real,
                candidate_pairs=candidates,
                technique=technique,
                temperature=temperature,
                evaluation_type=evaluation_type,
                few_shot_path=FEW_SHOT_PATH
            )
            
            # Adiciona ao conjunto da repetição atrelando o ID do TCC (evita colisão de índices)
            for (gi, ri) in validated:
                rep_merged.add((tcc_id, gi, ri))
            
            # Calcula recall, precision, PJ deste TCC
            metrics = compute_all_overlap_metrics(validated, len(comments_gen), len(comments_real))
            rep_recalls.append(metrics["recall"])
            rep_prec.append(metrics["precision"])
            rep_pj.append(metrics["pseudo_jaccard"])
            
            rep_n += len(comments_gen) * len(comments_real)

        # Agrega os resultados desta repetição
        all_alignments.append(rep_merged)
        recalls.append(sum(rep_recalls) / len(rep_recalls) if rep_recalls else 0.0)
        precisions.append(sum(rep_prec) / len(rep_prec) if rep_prec else 0.0)
        pj_vals.append(sum(rep_pj) / len(rep_pj) if rep_pj else 0.0)
        n_pairs_per_rep.append(rep_n)

    # ── 3. CÁLCULO DAS MÉTRICAS GLOBAIS DA CONFIGURAÇÃO ───────────────────────
    scr = compute_scr(all_alignments)
    cv_r  = compute_cv(recalls)
    cv_p  = compute_cv(precisions)
    cv_pj = compute_cv(pj_vals)
    acc   = compute_acc(all_alignments, gt_union, n_pairs_per_rep) if gt_union else 0.0

    return {
        "technique":      technique,
        "temperature":    temperature,
        "scr":            scr,
        "cv_recall":      cv_r,
        "cv_precision":   cv_p,
        "cv_pj":          cv_pj,
        "acc":            acc,
        "mean_recall":    sum(recalls) / len(recalls) if recalls else 0.0,
        "mean_precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "mean_pj":        sum(pj_vals) / len(pj_vals) if pj_vals else 0.0,
    }


# ── Seleção da configuração ótima ─────────────────────────────────────────────

def select_optimal_config(df: pd.DataFrame) -> dict:
    """
    Otimiza baseado nas métricas principais.
    Em geral: Maior SCR + menor CV + Maior Acc (e bom Pseudo-Jaccard).
    """
    d = df.copy()
    d["cv_mean"] = (d["cv_recall"] + d["cv_precision"] + d["cv_pj"]) / 3

    def _norm(col: pd.Series, higher_better: bool) -> pd.Series:
        rng = col.max() - col.min()
        normed = (col - col.min()) / (rng + 1e-9)
        return normed if higher_better else 1 - normed

    # Pesos equilibrados para encontrar a técnica mais robusta
    d["score"] = (
        _norm(d["scr"],     True)
        + _norm(d["cv_mean"], False)
        + _norm(d["acc"],   True)
        + _norm(d["mean_pj"], True)
    )
    best = d.loc[d["score"].idxmax()]
    return best.to_dict()


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> dict:
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    # ── CONTROLE ──
    EVAL_TYPE = "geral" 
    # A variável REF_FILE foi removida, pois agora usamos o REFERENCE_DIR
    # ──────────────

    logger.info("Descobrindo pares humano/IA nos diretórios de dados…")
    all_pairs = discover_pairs(HUMAN_DIR, AI_DIR)
    
    pairs = sample_pairs(all_pairs, N_PRELIMINARY_PAPERS, RANDOM_SEED)

    for p in pairs:
        print(f"TCC: {p['tcc_id']}")
        print(f" - Comentários Humanos (Semânticos): {len(p['human_semantic'])}")
        print(f" - Comentários IA (Semânticos): {len(p['ai_semantic'])}")
    if not pairs:
        logger.error("Nenhum par de dados encontrado. Abortando execução.")
        return {}

    configs = list(product(PROMPTING_TECHNIQUES, TEMPERATURES))
    logger.info(
        "%d configs × %d repetições = %d execuções (Avaliação: %s)",
        len(configs), N_REPETITIONS, len(configs) * N_REPETITIONS, EVAL_TYPE.upper()
    )

    rows = []
    for technique, temperature in tqdm(configs, desc="Configurações"):
        logger.info("▶ técnica=%-4s | temp=%.1f", technique, temperature)
        result = run_configuration(pairs, technique, temperature, EVAL_TYPE)
        rows.append(result)
        logger.info(
            "  Acc=%.4f | SCR=%.4f | CV_pj=%.4f | Rec=%.4f | Prec=%.4f",
            result["acc"], result["scr"], result["cv_pj"], result["mean_recall"], result["mean_precision"]
        )

    df = pd.DataFrame(rows)
    csv_path = os.path.join(RESULTS_DIR, "exp_preliminary_results.csv")
    df.to_csv(csv_path, index=False)
    logger.info("Resultados salvos em %s", csv_path)

    optimal = select_optimal_config(df)
    opt_path = os.path.join(RESULTS_DIR, "optimal_config.json")
    with open(opt_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in optimal.items()}, f, ensure_ascii=False, indent=2)

    logger.info(
        "✔ Config ótima → técnica=%s | temp=%.1f | Acc=%.4f | SCR=%.4f",
        optimal["technique"], optimal["temperature"], optimal["acc"], optimal["scr"]
    )
    return optimal


if __name__ == "__main__":
    main()