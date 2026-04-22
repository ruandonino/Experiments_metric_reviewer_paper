"""
Experimento 3 – Validação Semântica e Cobertura de Conceitos.

Recebe três JSONs por TCC:
  - Revisão humana        (*_human.json)  → padrão-ouro
  - Revisão multiagente   (*_multi.json)  → sistema proposto
  - Revisão agente único  (*_single.json) → linha de base

Pipeline de avaliação:
  Estágio 1 – Alinhamento Muitos-para-Muitos com Comitê de Juízes:
    - 3 modelos LLM avaliam cada par (c_ia, c_humano)
    - X rodadas com permutações aleatórias (anti-viés de posição)
    - Validação: par aceito por >= 2 modelos em >= 3 das X rodadas
    - Delay entre chamadas à API para evitar rate-limit
    - Progresso detalhado exibido em tempo real

  Estágio 2 – Cálculo das Métricas:
    Recall Semântico, Precisão Semântica, Pseudo-Jaccard Semântico

  X repetições independentes por par (TCC, arquitetura).
  Métricas finais = média das X repetições.

Diferença em relação ao Experimento 2:
  - Usa observacao_semantica em vez de observacao_normativa
  - evaluation_type="semantico" ajusta os critérios de julgamento
    do comitê para equivalência conceitual/metodológica

Saídas geradas:
  results/exp3_semantic_results.csv             ← métricas agregadas
  results/exp3_semantic_results_per_rep.csv     ← métricas por repetição
  results/exp3_semantic_pairs.json              ← pares similares com textos
  results/exp3_semantic_*_checkpoint.* ← checkpoints intermediários
"""

from __future__ import annotations
import json
import logging
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from config import (
    RESULTS_DIR,
    RANDOM_SEED,
    N_REPETITIONS,
    N_ALIGNMENT_ROUNDS, # <-- Importação corrigida para respeitar seu config.py
    JUDGE_MODELS,
)
from pipeline.loader import discover_experiment_inputs
from pipeline.committee import (
    run_committee_alignment,
    AlignmentResult,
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
# Define o número de threads paralelas (ajuste conforme o limite da sua API)
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "3"))


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers gerais
# ═══════════════════════════════════════════════════════════════════════════════

def load_optimal_config() -> dict:
    """
    Carrega a configuração ótima gerada pelo Experimento Preliminar.
    Caso o arquivo não exista, retorna a configuração padrão (técnica RB).
    """
    path = os.path.join(RESULTS_DIR, "optimal_config.json")
    if not Path(path).exists():
        logger.warning(
            "optimal_config.json não encontrado. "
            "Usando técnica padrão RB. "
            "Execute run_preliminary.py para determinar a configuração ótima."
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
    """Retorna um resultado vazio padronizado para pares sem comentários."""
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
    tcc_id:         str,
    architecture:   str,
    n_reps:         int,
    rep_results:    list[AlignmentResult],
    mean_recall:    float,
    mean_precision: float,
    mean_pj:        float,
) -> dict:
    """Constrói o registro JSON completo de pares validados semânticos."""

    # ── Dados detalhados por repetição ────────────────────────────────────────
    repetitions_data = []
    for result in rep_results:
        repetitions_data.append({
            "repetition":      result.repetition,
            "seed":            result.seed,
            "n_validated":     len(result.validated_pairs),
            "total_pairs":     result.total_pairs,
            "total_api_calls": result.total_api_calls,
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

    # ── Pares de consenso ─────────────────────────────────────────────────────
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

    min_reps_for_consensus = max(1, (n_reps + 1) // 2)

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
        "tcc_id":                 tcc_id,
        "architecture":           architecture,
        "evaluation_type":        "semantico",
        "metrics": {
            "recall":         round(mean_recall,    4),
            "precision":      round(mean_precision, 4),
            "pseudo_jaccard": round(mean_pj,        4),
        },
        "n_repetitions":          n_reps,
        "min_reps_for_consensus": min_reps_for_consensus,
        "n_consensus_pairs":      len(consensus_pairs),
        "consensus_pairs":        consensus_pairs,
        "repetitions":            repetitions_data,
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
    Executa o pipeline semântico n_reps vezes para um par (TCC, arquitetura).
    """
    n_ai  = len(comments_ai)
    n_hum = len(comments_hum)

    print("\n" + "═" * 70)
    print(f"  TCC={tcc_id} | Arquitetura={architecture} | Tipo=SEMÂNTICO")
    print(
        f"  Comentários IA={n_ai} | Comentários Humanos={n_hum} | "
        f"Pares totais={n_ai * n_hum}"
    )
    print(
        f"  Repetições={n_reps} | Rodadas/rep={N_ALIGNMENT_ROUNDS} | "
        f"Modelos={len(JUDGE_MODELS)}"
    )
    total_calls_est = n_ai * n_hum * len(JUDGE_MODELS) * N_ALIGNMENT_ROUNDS * n_reps
    print(f"  Total estimado de chamadas à API: {total_calls_est}")
    print("═" * 70)

    if not comments_ai or not comments_hum:
        logger.warning(
            "Comentários semânticos vazios para TCC=%s arq=%s; pulando.",
            tcc_id, architecture,
        )
        empty_metrics = _empty_result(tcc_id, architecture, n_ai, n_hum)
        empty_record  = {
            "tcc_id":          tcc_id,
            "architecture":    architecture,
            "evaluation_type": "semantico",
            "metrics": {
                "recall":         None,
                "precision":      None,
                "pseudo_jaccard": None,
            },
            "n_repetitions":          0,
            "min_reps_for_consensus": 0,
            "n_consensus_pairs":      0,
            "consensus_pairs":        [],
            "repetitions":            [],
        }
        return empty_metrics, empty_record

    recalls, precisions, pj_scores, n_validated_list = [], [], [], []
    repetition_records:     list[dict]            = []
    rep_alignment_results:  list[AlignmentResult] = []

    for rep in range(n_reps):
        seed_rep = base_seed + rep

        print(f"\n  {'─' * 66}")
        print(
            f"  REPETIÇÃO {rep + 1}/{n_reps} | "
            f"TCC={tcc_id} | arq={architecture} | seed={seed_rep}"
        )
        print(f"  {'─' * 66}")

        # Executa o alinhamento pelo comitê com permutações aleatórias
        alignment = run_committee_alignment(
            comments_ai=comments_ai,
            comments_hum=comments_hum,
            technique=technique,
            temperature=TEMPERATURE,
            evaluation_type="semantico",       # ← critério semântico/conceitual
            seed=seed_rep,
            n_rounds=N_ALIGNMENT_ROUNDS,       # ← CORRIGIDO PARA USAR O SEU CONFIG
            min_rounds=DEFAULT_MIN_ROUNDS_TO_VALIDATE,
            min_models=DEFAULT_MIN_MODELS_TO_VALIDATE,
            accepted_levels=DEFAULT_ACCEPTED_LEVELS,
            tcc_id=tcc_id,
            architecture=architecture,
            repetition=rep + 1,
        )
        rep_alignment_results.append(alignment)

        # Calcula métricas a partir dos índices validados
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
            f"\n  Repetição {rep + 1}/{n_reps} concluída → "
            f"R={metrics['recall']:.4f} | "
            f"P={metrics['precision']:.4f} | "
            f"PJ={metrics['pseudo_jaccard']:.4f} | "
            f"pares_validados={len(alignment.validated_pairs)}"
        )

    # ── Métricas agregadas (média e desvio padrão entre repetições) ───────────
    mean_r  = float(np.mean(recalls))
    mean_p  = float(np.mean(precisions))
    mean_pj = float(np.mean(pj_scores))
    std_r   = float(np.std(recalls,    ddof=1)) if n_reps > 1 else 0.0
    std_p   = float(np.std(precisions, ddof=1)) if n_reps > 1 else 0.0
    std_pj  = float(np.std(pj_scores,  ddof=1)) if n_reps > 1 else 0.0

    print(f"\n  {'═' * 66}")
    print(
        f"  RESUMO FINAL | TCC={tcc_id} | arq={architecture} | "
        f"{n_reps} repetições"
    )
    print(f"  {'─' * 66}")
    print(f"  Recall        : {mean_r:.4f}  (±{std_r:.4f})")
    print(f"  Precisão      : {mean_p:.4f}  (±{std_p:.4f})")
    print(f"  Pseudo-Jaccard: {mean_pj:.4f}  (±{std_pj:.4f})")
    print(f"  Pares validados (média): {np.mean(n_validated_list):.1f}")
    print(f"  {'═' * 66}\n")

    # ── Constrói o registro de pares validados para o JSON ────────────────────
    pair_record = _build_pair_record(
        tcc_id=tcc_id,
        architecture=architecture,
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
    filename:         str,
) -> None:
    """Salva os pares de comentários similares em um arquivo JSON estruturado."""
    output = {
        "experiment":    "exp3_semantico",
        "description": (
            "Pares de comentários considerados similares pelo comitê de "
            "modelos LLM no Experimento 3 (Validação Semântica). "
            "O campo consensus_pairs contém os pares validados em pelo menos "
            "ceil(n_reps/2) repetições independentes. "
            "O campo repetitions contém os detalhes completos de cada "
            "repetição, incluindo os votos de cada modelo por rodada."
        ),
        "total_tccs":    len({r["tcc_id"] for r in all_pair_records}),
        "total_records": len(all_pair_records),
        "records":       all_pair_records,
    }

    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    total_consensus = sum(r["n_consensus_pairs"] for r in all_pair_records)
    logger.info(
        "✔ Pares semânticos salvos → %s | %d registros | %d pares de consenso",
        path, len(all_pair_records), total_consensus,
    )


def _save_checkpoint(
    rows:            list[dict],
    repetition_rows: list[dict],
    pair_records:    list[dict],
) -> None:
    """Salva resultados parciais para evitar perda de dados."""
    if rows:
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, "exp3_semantic_results_checkpoint.csv"),
            index=False,
        )
    if repetition_rows:
        pd.DataFrame(repetition_rows).to_csv(
            os.path.join(
                RESULTS_DIR, "exp3_semantic_results_per_rep_checkpoint.csv"
            ),
            index=False,
        )
    if pair_records:
        _save_pairs_json(pair_records, "exp3_semantic_pairs_checkpoint.json")


def _save_results(
    rows:            list[dict],
    repetition_rows: list[dict],
    pair_records:    list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Salva os resultados finais completos e retorna os DataFrames."""
    df_agg  = pd.DataFrame(rows)
    out_agg = os.path.join(RESULTS_DIR, "exp3_semantic_results.csv")
    df_agg.to_csv(out_agg, index=False)
    logger.info("✔ Métricas agregadas → %s  (%d linhas)", out_agg, len(df_agg))

    df_rep  = pd.DataFrame(repetition_rows)
    out_rep = os.path.join(RESULTS_DIR, "exp3_semantic_results_per_rep.csv")
    df_rep.to_csv(out_rep, index=False)
    logger.info("✔ Métricas por repetição → %s  (%d linhas)", out_rep, len(df_rep))

    _save_pairs_json(pair_records, "exp3_semantic_pairs.json")

    return df_agg, df_rep


def _print_final_summary(df: pd.DataFrame, title: str) -> None:
    """Exibe o resumo final das métricas por arquitetura."""
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + f"  RESUMO FINAL – {title}".center(68) + "║")
    print("╠" + "═" * 68 + "╣")

    valid = df.dropna(subset=["recall"])
    if valid.empty:
        print("║" + "  Nenhum resultado disponível.".center(68) + "║")
    else:
        for arch, grp in valid.groupby("architecture"):
            r_mean  = grp["recall"].mean()
            r_std   = grp["recall_std"].mean()
            p_mean  = grp["precision"].mean()
            p_std   = grp["precision_std"].mean()
            pj_mean = grp["pseudo_jaccard"].mean()
            pj_std  = grp["pseudo_jaccard_std"].mean()
            nv_mean = grp["n_validated_mean"].mean()

            print(f"║  Arquitetura : {arch:<53}║")
            print(f"║    Recall         : {r_mean:.4f}  (±{r_std:.4f}){' ' * 33}║")
            print(f"║    Precisão       : {p_mean:.4f}  (±{p_std:.4f}){' ' * 33}║")
            print(f"║    Pseudo-Jaccard : {pj_mean:.4f}  (±{pj_std:.4f}){' ' * 33}║")
            print(f"║    Pares valid.   : {nv_mean:.1f}{' ' * 48}║")
            print("║" + " " * 68 + "║")

    print("╚" + "═" * 68 + "╝\n")


# ═══════════════════════════════════════════════════════════════════════════════
# Função principal - AGORA COM PARALELISMO
# ═══════════════════════════════════════════════════════════════════════════════

def main(
    human_dir:  str | None = None,
    multi_dir:  str | None = None,
    single_dir: str | None = None,
    technique:  str | None = None,
    n_reps:     int | None = None,
) -> pd.DataFrame:
    """
    Executa o Experimento 3 completo com processamento paralelo.
    """
    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    # ── Resolve parâmetros ────────────────────────────────────────────────────
    human_dir  = human_dir  or os.getenv("HUMAN_DIR",  "data/human")
    multi_dir  = multi_dir  or os.getenv("MULTI_DIR",  "data/ai_multi")
    single_dir = single_dir or os.getenv("SINGLE_DIR", "data/ai_single")
    n_reps     = n_reps or N_REPETITIONS

    opt       = load_optimal_config()
    technique = technique or str(opt["technique"])

    logger.info(
        "Exp. 3 | técnica=%s | rounds=%d | min_rounds=%d | "
        "min_models=%d | reps=%d | max_workers=%d",
        technique,
        N_ALIGNMENT_ROUNDS,
        DEFAULT_MIN_ROUNDS_TO_VALIDATE,
        DEFAULT_MIN_MODELS_TO_VALIDATE,
        n_reps,
        MAX_WORKERS
    )

    # ── Carrega entradas ──────────────────────────────────────────────────────
    inputs = discover_experiment_inputs(human_dir, multi_dir, single_dir)
    if not inputs:
        logger.error(
            "Nenhuma entrada encontrada. "
            "Verifique os diretórios e a convenção de nomes dos arquivos."
        )
        return pd.DataFrame()

    total_tccs      = len(inputs)
    total_pipelines = total_tccs * 2 * n_reps

    total_api_calls_est = sum(
        (
            len(e["multi_semantic"]) * len(e["human_semantic"])
            + len(e["single_semantic"]) * len(e["human_semantic"])
        ) * len(JUDGE_MODELS) * N_ALIGNMENT_ROUNDS * n_reps
        for e in inputs
    )

    # ── Cabeçalho ─────────────────────────────────────────────────────────────
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║" + "  EXPERIMENTO 3 – VALIDAÇÃO SEMÂNTICA (PARALELO)".center(68) + "║")
    print("╠" + "═" * 68 + "╣")
    print(f"║  Técnica de prompting     : {technique:<39}║")
    print(f"║  Temperatura              : {TEMPERATURE:<39}║")
    print(f"║  TCCs a avaliar           : {total_tccs:<39}║")
    print(f"║  Arquiteturas             : {'multi + single':<39}║")
    print(f"║  Repetições por par       : {n_reps:<39}║")
    print(f"║  Rodadas por repetição    : {N_ALIGNMENT_ROUNDS:<39}║")
    print(f"║  Modelos juízes           : {len(JUDGE_MODELS):<39}║")
    print(f"║  Critério (rodadas)       : {f'>= {DEFAULT_MIN_ROUNDS_TO_VALIDATE}/{N_ALIGNMENT_ROUNDS} rodadas':<39}║")
    print(f"║  Critério (modelos)       : {f'>= {DEFAULT_MIN_MODELS_TO_VALIDATE}/{len(JUDGE_MODELS)} modelos':<39}║")
    print(f"║  Execuções do pipeline    : {total_pipelines:<39}║")
    print(f"║  Chamadas à API (estimado): {total_api_calls_est:<39}║")
    print(f"║  Threads em paralelo      : {MAX_WORKERS:<39}║")
    print("╚" + "═" * 68 + "╝\n")

    rows             = []
    repetition_rows  = []
    all_pair_records = []
    completed_pairs  = 0
    total_pairs      = total_tccs * 2

    # ── Início do Pool de Execução Paralela ───────────────────────────────────
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {}

        # 1. Submete todas as tarefas para o executor
        for idx, entry in enumerate(inputs):
            tcc_id = entry["tcc_id"]

            # Submete avaliação MULTI
            future_multi = executor.submit(
                evaluate_pair,
                comments_ai=entry["multi_semantic"],
                comments_hum=entry["human_semantic"],
                technique=technique,
                tcc_id=tcc_id,
                architecture="multi",
                n_reps=n_reps,
                base_seed=RANDOM_SEED,
            )
            futures[future_multi] = (tcc_id, "multi")

            # Submete avaliação SINGLE
            future_single = executor.submit(
                evaluate_pair,
                comments_ai=entry["single_semantic"],
                comments_hum=entry["human_semantic"],
                technique=technique,
                tcc_id=tcc_id,
                architecture="single",
                n_reps=n_reps,
                base_seed=RANDOM_SEED,
            )
            futures[future_single] = (tcc_id, "single")

        # 2. Coleta os resultados assim que cada thread termina
        for future in as_completed(futures):
            tcc_id, architecture = futures[future]
            completed_pairs += 1

            try:
                metrics_row, record = future.result()

                # Salva métricas principais ignorando a chave 'repetitions'
                rows.append({k: v for k, v in metrics_row.items() if k != "repetitions"})
                
                # Salva métricas por repetição
                for rep_rec in metrics_row.get("repetitions", []):
                    repetition_rows.append({
                        "tcc_id":       tcc_id,
                        "architecture": architecture,
                        **rep_rec,
                    })
                
                # Salva os pares validados em JSON
                all_pair_records.append(record)

                print(f"\n  [OK] Progresso Geral: {completed_pairs}/{total_pairs} "
                      f"| TCC: {tcc_id} | Arq: {architecture.upper()}")

                # Realiza checkpoint seguro a cada tarefa concluída
                _save_checkpoint(rows, repetition_rows, all_pair_records)

            except Exception as exc:
                logger.error(f"Falha ao processar TCC {tcc_id} ({architecture}): {exc}")
                print(f"\n  [ERRO] Falha no TCC {tcc_id} ({architecture}): {exc}")

    # ── Salva resultados finais ───────────────────────────────────────────────
    df_agg, _ = _save_results(rows, repetition_rows, all_pair_records)

    # ── Resumo final ──────────────────────────────────────────────────────────
    _print_final_summary(df_agg, "Exp. 3 – Semântico")

    return df_agg


if __name__ == "__main__":
    main()