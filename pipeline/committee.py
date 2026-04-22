"""
pipeline/committee.py

Módulo compartilhado de alinhamento por comitê de modelos LLM.
"""

from __future__ import annotations
import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed # <-- IMPORTAÇÃO ADICIONADA

import litellm

from config import JUDGE_MODELS
from config import N_ALIGNMENT_ROUNDS, MIN_ROUNDS_TO_ADVANCE, DEFAULT_MIN_MODELS_TO_VALIDATE 

from pipeline.prompts import build_pairwise_prompt

logger = logging.getLogger(__name__)

# ── Parâmetros padrão ─────────────────────────────────────────────────────────
DEFAULT_N_ROUNDS               = N_ALIGNMENT_ROUNDS
DEFAULT_MIN_ROUNDS_TO_VALIDATE = MIN_ROUNDS_TO_ADVANCE
DEFAULT_MIN_MODELS_TO_VALIDATE = DEFAULT_MIN_MODELS_TO_VALIDATE
DEFAULT_ACCEPTED_LEVELS        = frozenset({"Médio", "Alto"})

# ── Controle de taxa de requisições ──────────────────────────────────────────
API_CALL_DELAY_SECONDS    = 1.0
INTER_ROUND_DELAY_SECONDS = 5.0


# ═══════════════════════════════════════════════════════════════════════════════
# Estrutura de dados para um par validado
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ValidatedPair:
    """
    Representa um par de comentários considerado similar
    após o processo de alinhamento pelo comitê.
    """
    ai_idx:            int               # índice do comentário de IA
    human_idx:         int               # índice do comentário humano
    ai_comment:        str               # texto do comentário de IA
    human_comment:     str               # texto do comentário humano
    rounds_accepted:   int               # em quantas rodadas o par foi aceito
    n_rounds:          int               # total de rodadas executadas
    min_rounds:        int               # critério mínimo de rodadas
    min_models:        int               # critério mínimo de modelos
    votes_per_round:   list[dict]        # votos detalhados por rodada
    evaluation_type:   str               # "normativo" | "semantico"
    tcc_id:            str  = ""
    architecture:      str  = ""
    repetition:        int  = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ═══════════════════════════════════════════════════════════════════════════════
# Resultado completo do alinhamento
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class AlignmentResult:
    """
    Encapsula os resultados completos de uma execução do pipeline
    de alinhamento para um par (TCC, arquitetura, repetição).
    """
    tcc_id:          str
    architecture:    str
    repetition:      int
    evaluation_type: str
    seed:            int
    validated_pairs: list[ValidatedPair]      = field(default_factory=list)
    # Índices dos pares validados (para compatibilidade com metrics.py)
    validated_indices: set[tuple[int, int]]   = field(default_factory=set)
    total_pairs:     int  = 0
    total_api_calls: int  = 0

    def to_dict(self) -> dict:
        return {
            "tcc_id":          self.tcc_id,
            "architecture":    self.architecture,
            "repetition":      self.repetition,
            "evaluation_type": self.evaluation_type,
            "seed":            self.seed,
            "total_pairs":     self.total_pairs,
            "total_api_calls": self.total_api_calls,
            "n_validated":     len(self.validated_pairs),
            "validated_pairs": [p.to_dict() for p in self.validated_pairs],
        }


# ═══════════════════════════════════════════════════════════════════════════════
# Chamada individual a um modelo juiz
# ═══════════════════════════════════════════════════════════════════════════════

def _call_judge(
    model:           str,
    comment_ai:      str,
    comment_hum:     str,
    technique:       str,
    temperature:     float,
    evaluation_type: str,
) -> Optional[str]:
    """
    Solicita ao modelo juiz a classificação de similaridade entre um par.
    Aplica delay após cada chamada para respeitar limites de requisições.
    """
    messages = build_pairwise_prompt(
        comment_gen=comment_ai,
        comment_real=comment_hum,
        technique=technique,
        evaluation_type=evaluation_type,
        few_shot_path="data/few_shot_examples.json",
    )
    try:
        response = litellm.completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=1000,
        )
        content = response.choices[0].message.content.strip()
        start   = content.find("{")
        end     = content.rfind("}") + 1
        data    = json.loads(content[start:end])
        level   = data.get("level", "Nenhum")
        result  = level if level in {"Nenhum", "Fraco", "Médio", "Alto"} else None

        logger.debug("    [judge] %s → %s", model.split("/")[-1], result)
        return result

    except Exception as exc:
        logger.warning("    [judge] %s falhou: %s", model, exc)
        return None

    finally:
        time.sleep(API_CALL_DELAY_SECONDS)


# ═══════════════════════════════════════════════════════════════════════════════
# Alinhamento Muitos-para-Muitos com Comitê e Permutações
# ═══════════════════════════════════════════════════════════════════════════════

def run_committee_alignment(
    comments_ai:      list[str],
    comments_hum:     list[str],
    technique:        str,
    temperature:      float,
    evaluation_type:  str,
    seed:             int,
    n_rounds:         int            = DEFAULT_N_ROUNDS,
    min_rounds:       int            = DEFAULT_MIN_ROUNDS_TO_VALIDATE,
    min_models:       int            = DEFAULT_MIN_MODELS_TO_VALIDATE,
    accepted_levels:  frozenset[str] = DEFAULT_ACCEPTED_LEVELS,
    tcc_id:           str            = "",
    architecture:     str            = "",
    repetition:       int            = 0,
) -> AlignmentResult:
    """
    Executa o alinhamento muitos-para-muitos com comitê de modelos LLM,
    repetido n_rounds vezes com permutações aleatórias distintas.
    """
    rng = random.Random(seed)

    n_ai  = len(comments_ai)
    n_hum = len(comments_hum)

    total_pairs     = n_ai * n_hum
    calls_per_round = total_pairs * len(JUDGE_MODELS)
    total_api_calls_est = total_pairs * len(JUDGE_MODELS) * n_rounds

    prefix = (
        f"[TCC={tcc_id} | arq={architecture} | rep={repetition}]"
        if tcc_id else "[committee]"
    )

    logger.info(
        "%s Iniciando alinhamento | "
        "ai=%d | human=%d | %d pares × %d modelos × %d rodadas = %d chamadas",
        prefix, n_ai, n_hum,
        total_pairs, len(JUDGE_MODELS), n_rounds, total_api_calls_est,
    )

    pair_votes: dict[tuple[int, int], list[dict]] = {
        (i, j): []
        for i in range(n_ai)
        for j in range(n_hum)
    }

    global_call_count = 0

    for round_idx in range(n_rounds):
        ai_order  = list(range(n_ai))
        hum_order = list(range(n_hum))
        rng.shuffle(ai_order)
        rng.shuffle(hum_order)

        pairs_done       = 0
        pairs_accepted_r = 0

        print(
            f"\n  {prefix} Rodada {round_idx + 1}/{n_rounds} | "
            f"{total_pairs} pares a avaliar | "
            f"{calls_per_round} chamadas de API nesta rodada"
        )
        print(
            f"  {'Par':>6}  {'Avaliado':>9}  {'Restante':>9}  "
            f"{'Modelo':<30}  {'Nível':<8}  {'Aceitos na Rodada':>18}"
        )
        print(f"  {'-'*90}")

        for i in ai_order:
            for j in hum_order:
                pairs_done      += 1
                pairs_remaining  = total_pairs - pairs_done
                round_vote_dict  = {}   # model_name → level

                # ── INÍCIO DA EXECUÇÃO PARALELA DOS MODELOS ────────────────────
                with ThreadPoolExecutor(max_workers=len(JUDGE_MODELS)) as executor:
                    
                    # Cria as tarefas para cada modelo
                    futures = {
                        executor.submit(
                            _call_judge,
                            model=model,
                            comment_ai=comments_ai[i],
                            comment_hum=comments_hum[j],
                            technique=technique,
                            temperature=temperature,
                            evaluation_type=evaluation_type,
                        ): model
                        for model in JUDGE_MODELS
                    }

                    # Processa os resultados à medida que cada API responde
                    for future in as_completed(futures):
                        model = futures[future]
                        model_short = model.split("/")[-1]
                        global_call_count += 1
                        
                        try:
                            level = future.result()
                        except Exception as exc:
                            logger.warning(f"Erro na thread do modelo {model}: {exc}")
                            level = None
                            
                        round_vote_dict[model_short] = level

                        # Print individual da resposta (pode aparecer fora de ordem)
                        print(
                            f"  {f'({i},{j})':>6}  "
                            f"{pairs_done:>9}  "
                            f"{pairs_remaining:>9}  "
                            f"{model_short:<30}  "
                            f"{str(level):<8}  "
                            f"{'—':>18}"
                        )
                # ── FIM DA EXECUÇÃO PARALELA ───────────────────────────────────

                # Registra os votos desta rodada para o par
                pair_votes[(i, j)].append({
                    "round":  round_idx,
                    "votes":  round_vote_dict,
                })

                # Verifica se o par foi aceito nesta rodada
                models_accepted = sum(
                    1 for v in round_vote_dict.values()
                    if v in accepted_levels
                )
                if models_accepted >= min_models:
                    pairs_accepted_r += 1

                print(
                    f"  {f'({i},{j})':>6}  "
                    f"{pairs_done:>9}  "
                    f"{pairs_remaining:>9}  "
                    f"{'↳ RESUMO DO PAR':<30}  "
                    f"{f'{models_accepted}/{len(JUDGE_MODELS)} mod.':<8}  "
                    f"{pairs_accepted_r:>18} aceito(s)"
                )

        if round_idx < n_rounds - 1:
            logger.info(
                "%s Rodada %d concluída | aguardando %.1fs...",
                prefix, round_idx + 1, INTER_ROUND_DELAY_SECONDS,
            )
            time.sleep(INTER_ROUND_DELAY_SECONDS)

        print(
            f"\n  {prefix} Rodada {round_idx + 1} concluída | "
            f"{pairs_accepted_r}/{total_pairs} pares aceitos por "
            f">= {min_models} modelos nesta rodada"
        )

    # ── Aplica critério de validação final ────────────────────────────────────
    print(f"\n  {prefix} Aplicando critério de validação final...")
    print(
        f"  Critério: aceito por >= {min_models} modelos "
        f"em >= {min_rounds} das {n_rounds} rodadas"
    )

    validated_pairs:   list[ValidatedPair]      = []
    validated_indices: set[tuple[int, int]]     = set()

    for (i, j), rounds_list in pair_votes.items():
        rounds_accepted = 0
        for round_entry in rounds_list:
            models_accepted = sum(
                1 for v in round_entry["votes"].values()
                if v in accepted_levels
            )
            if models_accepted >= min_models:
                rounds_accepted += 1

        if rounds_accepted >= min_rounds:
            validated_indices.add((i, j))
            validated_pairs.append(
                ValidatedPair(
                    ai_idx=i,
                    human_idx=j,
                    ai_comment=comments_ai[i],
                    human_comment=comments_hum[j],
                    rounds_accepted=rounds_accepted,
                    n_rounds=n_rounds,
                    min_rounds=min_rounds,
                    min_models=min_models,
                    votes_per_round=rounds_list,
                    evaluation_type=evaluation_type,
                    tcc_id=tcc_id,
                    architecture=architecture,
                    repetition=repetition,
                )
            )

    # Ordena por (ai_idx, human_idx) para saída consistente
    validated_pairs.sort(key=lambda p: (p.ai_idx, p.human_idx))

    print(
        f"\n  {prefix} RESULTADO DO ALINHAMENTO\n"
        f"  {'─'*50}\n"
        f"  Total de pares avaliados  : {total_pairs}\n"
        f"  Pares validados           : {len(validated_pairs)}\n"
        f"  Pares descartados         : {total_pairs - len(validated_pairs)}\n"
        f"  Total de chamadas à API   : {global_call_count}\n"
        f"  {'─'*50}"
    )

    logger.info(
        "%s Alinhamento concluído | %d/%d pares validados | %d chamadas à API",
        prefix, len(validated_pairs), total_pairs, global_call_count,
    )

    return AlignmentResult(
        tcc_id=tcc_id,
        architecture=architecture,
        repetition=repetition,
        evaluation_type=evaluation_type,
        seed=seed,
        validated_pairs=validated_pairs,
        validated_indices=validated_indices,
        total_pairs=total_pairs,
        total_api_calls=global_call_count,
    )