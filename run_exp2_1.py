"""
Experimento 2 – Validação Normativa via Métricas de Interseção Direcional.

Ao final do experimento, salva em JSON os pares de comentários
considerados similares para cada par (TCC, arquitetura).
"""

from __future__ import annotations
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


from config import (
    FEW_SHOT_PATH,
    RESULTS_DIR,
    RANDOM_SEED,
    N_REPETITIONS,
    JUDGE_MODELS,
)
from pipeline.loader import discover_experiment_inputs
from pipeline.committee import (
    run_committee_alignment,
    AlignmentResult,
    ValidatedPair,
    DEFAULT_N_ROUNDS,
    DEFAULT_MIN_ROUNDS_TO_VALIDATE,
    DEFAULT_MIN_MODELS_TO_VALIDATE,
    DEFAULT_ACCEPTED_LEVELS,
)
from pipeline.metrics import compute_all_overlap_metrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

TEMPERATURE = 1.0


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def load_optimal_config() -> dict:
    path = os.path.join(RESULTS_DIR, "optimal_config.json")
    if not Path(path).exists():
        logger.warning(
            "optimal_config.json não encontrado. Usando técnica padrão RB."
        )
        return {"technique": "RB", "temperature": 0.0}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _empty_result(
    tcc_id:       str,
    architecture: str,
    n_gen:        int,
    n_real:       int,
) -> dict:
    return {
        "tcc_id":             tcc_id,
        "architecture":       architecture,
        "recall":             None,
        "precision":          None,
        "pseudo_jaccard":     None,
        "recall_std":         None,
        "precision_std":      None,
        "pseudo_jaccard_std": None,
        "n_gen":              n_gen,
        "n_real":             n_real,
        "n_validated_mean":   None,
        "n_repetitions":      0,
        "repetitions":        [],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Serialização dos pares validados
# ═══════════════════════════════════════════════════════════════════════════════

def _build_pair_record(
    tcc_id:          str,
    architecture:    str,
    evaluation_type: str,
    n_reps:          int,
    rep_results:     list[AlignmentResult],
    mean_recall:     float,
    mean_precision:  float,
    mean_pj:         float,
) -> dict:
    """
    Constrói o registro JSON completo de pares validados para um
    par (TCC, arquitetura), consolidando todas as repetições.

    Estrutura do registro:
    {
      "tcc_id":          str,
      "architecture":    str,
      "evaluation_type": str,
      "metrics": {
        "recall":         float,
        "precision":      float,
        "pseudo_jaccard": float,
      },
      "n_repetitions":   int,
      "repetitions": [
        {
          "repetition":      int,
          "seed":            int,
          "n_validated":     int,
          "recall":          float,
          "precision":       float,
          "pseudo_jaccard":  float,
          "validated_pairs": [
            {
              "ai_idx":        int,
              "human_idx":     int,
              "ai_comment":    str,
              "human_comment": str,
              "rounds_accepted": int,
              "votes_per_round": [...]
            },
            ...
          ]
        },
        ...
      ],
      "consensus_pairs": [
        // pares validados em TODAS as repetições (máximo consenso)
        {
          "ai_idx":          int,
          "human_idx":       int,
          "ai_comment":      str,
          "human_comment":   str,
          "n_reps_validated": int,   // em quantas reps o par foi validado
        },
        ...
      ]
    }
    """
    # ── Resultados por repetição ──────────────────────────────────────────────
    repetitions_data = []
    all_rep_metrics  = []

    for result in rep_results:
        rep_metrics = compute_all_overlap_metrics(
            validated=result.validated_indices,
            n_gen=len(set(p.ai_idx for p in result.validated_pairs))
            if result.validated_pairs else 0,
            n_real=result.total_pairs // max(
                len(set(p.ai_idx for p in result.validated_pairs)), 1
            ),
        )
        all_rep_metrics.append(rep_metrics)

        repetitions_data.append({
            "repetition":      result.repetition,
            "seed":            result.seed,
            "n_validated":     len(result.validated_pairs),
            "total_pairs":     result.total_pairs,
            "total_api_calls": result.total_api_calls,
            "recall":          rep_metrics["recall"],
            "precision":       rep_metrics["precision"],
            "pseudo_jaccard":  rep_metrics["pseudo_jaccard"],
            "validated_pairs": [
                {
                    "ai_idx":          p.ai_idx,
                    "human_idx":       p.human_idx,
                    "ai_comment":      p.ai_comment,
                    "human_comment":   p.human_comment,
                    "rounds_accepted": p.rounds_accepted,
                    "n_rounds":        p.n_rounds,
                    "votes_per_round": p.votes_per_round,
                }
                for p in result.validated_pairs
            ],
        })

    # ── Pares de consenso: validados em >= ceil(n_reps / 2) repetições ────────
    # Conta em quantas repetições cada par (ai_idx, human_idx) foi validado
    pair_rep_count: dict[tuple[int, int], int] = {}
    pair_text_map:  dict[tuple[int, int], dict] = {}

    for result in rep_results:
        for p in result.validated_pairs:
            key = (p.ai_idx, p.human_idx)
            pair_rep_count[key] = pair_rep_count.get(key, 0) + 1
            if key not in pair_text_map:
                pair_text_map[key] = {
                    "ai_comment":    p.ai_comment,
                    "human_comment": p.human_comment,
                }

    min_reps_for_consensus = max(1, (n_reps + 1) // 2)   # maioria simples
    consensus_pairs = [
        {
            "ai_idx":           key[0],
            "human_idx":        key[1],
            "ai_comment":       pair_text_map[key]["ai_comment"],
            "human_comment":    pair_text_map[key]["human_comment"],
            "n_reps_validated": count,
            "validated_in_all": count == n_reps,
        }
        for key, count in sorted(pair_rep_count.items())
        if count >= min_reps_for_consensus
    ]

    return {
        "tcc_id":          tcc_id,
        "architecture":    architecture,
        "evaluation_type": evaluation_type,
        "metrics": {
            "recall":         round(mean_recall,    4),
            "precision":      round(mean_precision, 4),
            "pseudo_jaccard": round(mean_pj,        4),
        },
        "n_repetitions":         n_reps,
        "min_reps_for_consensus": min_reps_for_consensus,
        "n_consensus_pairs":     len(consensus_pairs),
        "consensus_pairs":       consensus_pairs,
        "repetitions":           repetitions_data,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Avaliação de um par (TCC, arquitetura)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_pair(
    comments_ai:  list[str],
    comments_hum: list[str],
    technique:    str,
    tcc_id:       str,
    architecture: str,
    n_reps:       int,
    base_seed:    int,
) -> tuple[dict, dict]:
    """
    Executa o pipeline normativo n_reps vezes para um par (TCC, arquitetura).

    Returns
    -------
    (metrics_row, pair_record)
      metrics_row  : dicionário com métricas agregadas (para CSV)
      pair_record  : dicionário com pares validados e textos (para JSON)
    """
    n_ai  = len(comments_ai)
    n_hum = len(comments_hum)

    print("\n" + "═" * 70)
    print(f"  TCC={tcc_id} | Arquitetura={architecture} | Tipo=NORMATIVO")
    print(
        f"  Comentários IA={n_ai} | Comentários Humanos={n_hum} | "
        f"Pares totais={n_ai * n_hum}"
    )
    total_calls = n_ai * n_hum * len(JUDGE_MODELS) * DEFAULT_N_ROUNDS * n_reps
    print(f"  Total estimado de chamadas à API: {total_calls}")
    print("═" * 70)

    if not comments_ai or not comments_hum:
        logger.warning(
            "Comentários vazios para TCC=%s arq=%s; pulando.",
            tcc_id, architecture,
        )
        empty = _empty_result(tcc_id, architecture, n_ai, n_hum)
        empty_record = {
            "tcc_id": tcc_id, "architecture": architecture,
            "evaluation_type": "normativo",
            "metrics": {"recall": None, "precision": None, "pseudo_jaccard": None},
            "n_repetitions": 0, "consensus_pairs": [], "repetitions": [],
        }
        return empty, empty_record

    recalls, precisions, pj_scores, n_validated_list = [], [], [], []
    repetition_records  = []
    rep_alignment_results: list[AlignmentResult] = []

    for rep in range(n_reps):
        seed_rep = base_seed + rep

        print(f"\n  {'─'*66}")
        print(
            f"  REPETIÇÃO {rep + 1}/{n_reps} | "
            f"TCC={tcc_id} | arq={architecture} | seed={seed_rep}"
        )
        print(f"  {'─'*66}")

        # Executa o alinhamento e obtém o AlignmentResult completo
        alignment = run_committee_alignment(
            comments_ai=comments_ai,
            comments_hum=comments_hum,
            technique=technique,
            temperature=TEMPERATURE,
            evaluation_type="normativo",
            seed=seed_rep,
            n_rounds=DEFAULT_N_ROUNDS,
            min_rounds=DEFAULT_MIN_ROUNDS_TO_VALIDATE,
            min_models=DEFAULT_MIN_MODELS_TO_VALIDATE,
            accepted_levels=DEFAULT_ACCEPTED_LEVELS,
            tcc_id=tcc_id,
            architecture=architecture,
            repetition=rep + 1,
        )
        rep_alignment_results.append(alignment)

        metrics = compute_all_overlap_metrics(
            validated=alignment.validated_indices,
            n_gen=n_ai,
            n_real=n_hum,
        )

        recalls.append(metrics["recall"])
        precisions.append(metrics["precision"])
        pj_scores.append(metrics["pseudo_jaccard"])
        n_validated_list.append(len(alignment.validated_pairs))

        repetition_records.append({
            "repetition":     rep + 1,
            "seed":           seed_rep,
            "recall":         metrics["recall"],
            "precision":      metrics["precision"],
            "pseudo_jaccard": metrics["pseudo_jaccard"],
            "n_validated":    len(alignment.validated_pairs),
        })

        print(
            f"\n  Repetição {rep + 1} concluída → "
            f"R={metrics['recall']:.4f} | "
            f"P={metrics['precision']:.4f} | "
            f"PJ={metrics['pseudo_jaccard']:.4f} | "
            f"pares_validados={len(alignment.validated_pairs)}"
        )

    # ── Métricas agregadas ────────────────────────────────────────────────────
    mean_r  = float(np.mean(recalls))
    mean_p  = float(np.mean(precisions))
    mean_pj = float(np.mean(pj_scores))
    std_r   = float(np.std(recalls,    ddof=1)) if n_reps > 1 else 0.0
    std_p   = float(np.std(precisions, ddof=1)) if n_reps > 1 else 0.0
    std_pj  = float(np.std(pj_scores,  ddof=1)) if n_reps > 1 else 0.0

    print(f"\n  {'═'*66}")
    print(f"  RESUMO FINAL | TCC={tcc_id} | arq={architecture}")
    print(f"  {'─'*66}")
    print(f"  Recall        : {mean_r:.4f}  (±{std_r:.4f})")
    print(f"  Precisão      : {mean_p:.4f}  (±{std_p:.4f})")
    print(f"  Pseudo-Jaccard: {mean_pj:.4f}  (±{std_pj:.4f})")
    print(f"  Pares validados (média): {np.mean(n_validated_list):.1f}")
    print(f"  {'═'*66}\n")

    # ── Registro de pares validados (para JSON) ───────────────────────────────
    pair_record = _build_pair_record(
        tcc_id=tcc_id,
        architecture=architecture,
        evaluation_type="normativo",
        n_reps=n_reps,
        rep_results=rep_alignment_results,
        mean_recall=mean_r,
        mean_precision=mean_p,
        mean_pj=mean_pj,
    )

    metrics_row = {
        "tcc_id":             tcc_id,
        "architecture":       architecture,
        "recall":             mean_r,
        "precision":          mean_p,
        "pseudo_jaccard":     mean_pj,
        "recall_std":         std_r,
        "precision_std":      std_p,
        "pseudo_jaccard_std": std_pj,
        "n_gen":              n_ai,
        "n_real":             n_hum,
        "n_validated_mean":   float(np.mean(n_validated_list)),
        "n_repetitions":      n_reps,
        "repetitions":        repetition_records,
    }

    return metrics_row, pair_record


# ═══════════════════════════════════════════════════════════════════════════════
# I/O helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _save_pairs_json(
    all_pair_records: list[dict],
    filename: str,
) -> None:
    """
    Salva os pares validados em um arquivo JSON estruturado.

    Estrutura do arquivo:
    {
      "experiment":    "exp2_normativo",
      "total_tccs":    int,
      "total_records": int,
      "records": [
        {
          "tcc_id":          str,
          "architecture":    str,
          "evaluation_type": str,
          "metrics":         {...},
          "n_consensus_pairs": int,
          "consensus_pairs": [
            {
              "ai_idx":           int,
              "human_idx":        int,
              "ai_comment":       str,
              "human_comment":    str,
              "n_reps_validated": int,
              "validated_in_all": bool,
            },
            ...
          ],
          "repetitions": [...]
        },
        ...
      ]
    }
    """
    output = {
        "experiment":    "exp2_normativo",
        "description":   (
            "Pares de comentários considerados similares pelo comitê de "
            "modelos LLM no Experimento 2 (Validação Normativa). "
            "consensus_pairs contém pares validados em >= ceil(n_reps/2) "
            "repetições independentes."
        ),
        "total_tccs":    len({r["tcc_id"] for r in all_pair_records}),
        "total_records": len(all_pair_records),
        "records":       all_pair_records,
    }

    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    # Estatísticas rápidas
    total_consensus = sum(r["n_consensus_pairs"] for r in all_pair_records)
    logger.info(
        "✔ Pares validados salvos → %s | %d registros | %d pares de consenso",
        path, len(all_pair_records), total_consensus,
    )
    print(f"\n  ✔ Pares similares salvos → {path}")
    print(f"     Registros   : {len(all_pair_records)}")
    print(f"     Total de pares de consenso: {total_consensus}")


def _save_checkpoint(
    rows: list[dict],
    repetition_rows: list[dict],
    pair_records: list[dict],
) -> None:
    if rows:
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, "exp2_normative_results_checkpoint.csv"),
            index=False,
        )
    if repetition_rows:
        pd.DataFrame(repetition_rows).to_csv(
            os.path.join(RESULTS_DIR, "exp2_normative_results_per_rep_checkpoint.csv"),
            index=False,
        )
    if pair_records:
        _save_pairs_json(pair_records, "exp2_normative_pairs_checkpoint.json")


def _save_results(
    rows: list[dict],
    repetition_rows: list[dict],
    pair_records: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_agg = pd.DataFrame(rows)
    out_agg = os.path.join(RESULTS_DIR, "exp2_normative_results.csv")
    df_agg.to_csv(out_agg, index=False)
    logger.info("✔ Métricas agregadas → %s  (%d linhas)", out_agg, len(df_agg))

    df_rep = pd.DataFrame(repetition_rows)
    out_rep = os.path.join(RESULTS_DIR, "exp2_normative_results_per_rep.csv")
    df_rep.to_csv(out_rep, index=False)
    logger.info("✔ Métricas por repetição → %s  (%d linhas)", out_rep, len(df_rep))

    _save_pairs_json(pair_records, "exp2_normative_pairs.json")

    return df_agg, df_rep


def _print_final_summary(df: pd.DataFrame, title: str) -> None:
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + f"  RESUMO FINAL – {title}".center(68) + "║")
    print("╠" + "═" * 68 + "╣")
    for arch, grp in df.dropna(subset=["recall"]).groupby("architecture"):
        print(f"║  Arquitetura : {arch:<53}║")
        print(f"║    Recall         : {grp['recall'].mean():.4f}  (±{grp['recall_std'].mean():.4f}){' '*22}║")
        print(f"║    Precisão       : {grp['precision'].mean():.4f}  (±{grp['precision_std'].mean():.4f}){' '*22}║")
        print(f"║    Pseudo-Jaccard : {grp['pseudo_jaccard'].mean():.4f}  (±{grp['pseudo_jaccard_std'].mean():.4f}){' '*22}║")
        print(f"║    Pares valid.   : {grp['n_validated_mean'].mean():.1f}{' '*47}║")
        print("║" + " " * 68 + "║")
    print("╚" + "═" * 68 + "╝\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Função principal
# ═══════════════════════════════════════════════════════════════════════════════

def main(
    human_dir:  str | None = None,
    multi_dir:  str | None = None,
    single_dir: str | None = None,
    technique:  str | None = None,
    n_reps:     int | None = None,
) -> pd.DataFrame:
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    human_dir  = human_dir  or os.getenv("HUMAN_DIR",  "data/human")
    multi_dir  = multi_dir  or os.getenv("MULTI_DIR",  "data/ai_multi")
    single_dir = single_dir or os.getenv("SINGLE_DIR", "data/ai_single")
    n_reps     = n_reps or N_REPETITIONS

    opt       = load_optimal_config()
    technique = technique or str(opt["technique"])

    inputs = discover_experiment_inputs(human_dir, multi_dir, single_dir)
    if not inputs:
        logger.error("Nenhuma entrada encontrada. Verifique os diretórios.")
        return pd.DataFrame()

    total_tccs      = len(inputs)
    total_pipelines = total_tccs * 2 * n_reps
    total_api_calls_est = sum(
        (
            len(e["multi_normative"]) * len(e["human_normative"])
            + len(e["single_normative"]) * len(e["human_normative"])
        ) * len(JUDGE_MODELS) * DEFAULT_N_ROUNDS * n_reps
        for e in inputs
    )

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + "  EXPERIMENTO 2 – VALIDAÇÃO NORMATIVA".center(68) + "║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  Técnica de prompting     : {technique:<39}║")
    print(f"║  Temperatura              : {TEMPERATURE:<39}║")
    print(f"║  TCCs a avaliar           : {total_tccs:<39}║")
    print(f"║  Repetições por par       : {n_reps:<39}║")
    print(f"║  Execuções do pipeline    : {total_pipelines:<39}║")
    print(f"║  Chamadas à API (estimado): {total_api_calls_est:<39}║")
    print("╚" + "═" * 68 + "╝\n")

    rows             = []
    repetition_rows  = []
    all_pair_records = []      # ← acumula registros JSON de pares validados
    completed_pairs  = 0
    total_pairs      = total_tccs * 2

    for idx, entry in enumerate(inputs):
        tcc_id = entry["tcc_id"]
        print(
            f"\n{'▓' * 70}\n"
            f"  TCC {idx + 1}/{total_tccs}: {tcc_id}\n"
            f"{'▓' * 70}"
        )

        # ── Multiagente ───────────────────────────────────────────────────────
        completed_pairs += 1
        print(f"\n  Par {completed_pairs}/{total_pairs} | TCC={tcc_id} | Arquitetura=MULTI")

        metrics_multi, record_multi = evaluate_pair(
            comments_ai=entry["multi_normative"],
            comments_hum=entry["human_normative"],
            technique=technique,
            tcc_id=tcc_id,
            architecture="multi",
            n_reps=n_reps,
            base_seed=RANDOM_SEED,
        )
        rows.append({k: v for k, v in metrics_multi.items() if k != "repetitions"})
        for rep_rec in metrics_multi.get("repetitions", []):
            repetition_rows.append({"tcc_id": tcc_id, "architecture": "multi", **rep_rec})
        all_pair_records.append(record_multi)

        # ── Agente único ──────────────────────────────────────────────────────
        completed_pairs += 1
        print(f"\n  Par {completed_pairs}/{total_pairs} | TCC={tcc_id} | Arquitetura=SINGLE")

        metrics_single, record_single = evaluate_pair(
            comments_ai=entry["single_normative"],
            comments_hum=entry["human_normative"],
            technique=technique,
            tcc_id=tcc_id,
            architecture="single",
            n_reps=n_reps,
            base_seed=RANDOM_SEED,
        )
        rows.append({k: v for k, v in metrics_single.items() if k != "repetitions"})
        for rep_rec in metrics_single.get("repetitions", []):
            repetition_rows.append({"tcc_id": tcc_id, "architecture": "single", **rep_rec})
        all_pair_records.append(record_single)

        # Checkpoint após cada TCC
        _save_checkpoint(rows, repetition_rows, all_pair_records)
        print(f"\n  [checkpoint] Resultados salvos após TCC {idx + 1}/{total_tccs}")

    df_agg, _ = _save_results(rows, repetition_rows, all_pair_records)
    _print_final_summary(df_agg, "Exp. 2 – Normativo")

    return df_agg


if __name__ == "__main__":
    main()