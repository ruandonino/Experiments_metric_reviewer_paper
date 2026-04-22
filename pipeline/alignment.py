"""
Estágio 1 – Alinhamento Muitos-para-Muitos (BULK PROMPT) com permutações aleatórias.

Em vez de comparar par a par, envia todos os comentários em um único prompt.
Para cada rodada, a ordem dos comentários é embaralhada com semente distinta. 
Um par só avança se for validado pela maioria dos juízes em >= MIN_ROUNDS_TO_ADVANCE rodadas.
"""

from __future__ import annotations
import json
import logging
import random
from collections import Counter
from typing import Optional

import litellm

from config import JUDGE_MODELS, N_ALIGNMENT_ROUNDS, MIN_ROUNDS_TO_ADVANCE

logger = logging.getLogger(__name__)


# ── Construção do Prompt em Lote (Bulk) ───────────────────────────────────────

def build_bulk_alignment_prompt(
    comments_gen: list[str],
    comments_real: list[str],
    technique: str,
    evaluation_type: str
) -> list[dict]:
    """
    Cria um prompt único contendo todos os comentários gerados e reais.
    Pede ao modelo para identificar e retornar todos os pares similares.
    """
    context_label = (
        "normativa (conformidade com normas acadêmicas e de escrita)"
        if evaluation_type == "normativo"
        else "semântica (equivalência conceitual, técnica ou metodológica)"
    )
    
    system_base = (
        "Você é um juiz especializado na avaliação de revisões acadêmicas.\n"
        f"Sua tarefa é analisar duas listas de comentários e encontrar TODOS os pares que abordam a mesma solicitação {context_label}.\n"
        "Um par é considerado válido se o nível de relacionamento semântico/normativo entre eles for 'Médio' ou 'Alto'.\n"
    )
    
    if technique == "RB":
        system = system_base + (
            "## Rubrica de Alinhamento\n"
            "- **Médio**: Identificam o mesmo problema com diferença de detalhe ou formulação.\n"
            "- **Alto**: Semanticamente equivalentes na solicitação.\n"
            "Avalie estritamente com base nesta rubrica."
        )
    elif technique == "CoT":
        system = system_base + (
            "Para cada possível combinação, raciocine passo a passo:\n"
            "1. Qual a solicitação central do comentário da IA?\n"
            "2. Qual a solicitação central do comentário humano?\n"
            "3. Eles identificam o mesmo problema de forma 'Média' ou 'Alta'? Se sim, inclua o par na sua resposta."
        )
    else: # FS ou padrão
        system = system_base + "Seja rigoroso. Apenas una comentários que apontem exatamente o mesmo problema no texto."
        
    system += (
        "\n\nResponda APENAS com um JSON válido contendo a chave 'matches' com uma lista de objetos contendo 'ai_idx' e 'human_idx'. Exemplo:\n"
        '{"matches": [{"ai_idx": 0, "human_idx": 1}, {"ai_idx": 2, "human_idx": 0}]}'
    )

    # Formata as listas com seus índices atuais (embaralhados)
    gen_text = "\n".join(f"[{i}] {c}" for i, c in enumerate(comments_gen))
    real_text = "\n".join(f"[{i}] {c}" for i, c in enumerate(comments_real))
    
    user = (
        f"Comentários gerados pela IA:\n{gen_text}\n\n"
        f"Comentários da revisão humana:\n{real_text}\n\n"
        "Retorne APENAS o JSON com os pares encontrados. Se não houver nenhum, retorne {\"matches\": []}."
    )
    
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user}
    ]


# ── Chamada a um único juiz em Lote ───────────────────────────────────────────

def _call_bulk_alignment_judge(
    model: str,
    messages: list[dict],
    temperature: float,
) -> list[tuple[int, int]]:
    """
    Faz a chamada para o LLM e extrai a lista de pares (ai_idx, human_idx) do JSON retornado.
    """
    try:
        response = litellm.completion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=2000, # Aumentado pois o JSON de resposta pode ser longo
        )
        content = response.choices[0].message.content.strip()
        start = content.find("{")
        end   = content.rfind("}") + 1
        data  = json.loads(content[start:end])
        
        matches = data.get("matches", [])
        pairs = []
        for m in matches:
            if "ai_idx" in m and "human_idx" in m:
                pairs.append((int(m["ai_idx"]), int(m["human_idx"])))
                
        return pairs
    except Exception as exc:
        #logger.warning("[bulk_alignment] %s falhou ao processar lote: %s", model, exc)
        print(f"\n[ERRO CRÍTICO] Falha na chamada da API: {exc}\n")
        raise exc
        #return []


# ── Pipeline de alinhamento ───────────────────────────────────────────────────

def run_alignment_stage(
    comments_gen:  list[str],
    comments_real: list[str],
    technique:     str,
    temperature:   float,
    evaluation_type: str = "normativo",
    few_shot_path: str   = "data/few_shot_examples.json",
    seed: int            = 42,
) -> set[tuple[int, int]]:
    """
    Executa N_ALIGNMENT_ROUNDS rodadas. Em cada rodada, os comentários são 
    embaralhados e avaliados em LOTE.
    """
    if not comments_gen or not comments_real:
        logger.warning("[alignment] Lista de comentários vazia; retornando conjunto vazio.")
        return set()

    rng = random.Random(seed)
    global_pair_counts: Counter = Counter()

    for round_idx in range(N_ALIGNMENT_ROUNDS):
        # 1. Cria a matriz de embaralhamento
        gen_order  = list(range(len(comments_gen)))
        real_order = list(range(len(comments_real)))
        rng.shuffle(gen_order)
        rng.shuffle(real_order)

        # 2. Cria as listas embaralhadas que serão enviadas para o prompt
        shuffled_gen = [comments_gen[i] for i in gen_order]
        shuffled_real = [comments_real[i] for i in real_order]

        logger.debug("  [alignment] Iniciando rodada em lote %d/%d", round_idx + 1, N_ALIGNMENT_ROUNDS)

        messages = build_bulk_alignment_prompt(
            comments_gen=shuffled_gen,
            comments_real=shuffled_real,
            technique=technique,
            evaluation_type=evaluation_type
        )
        
        # Registra os votos individuais dos juízes nesta rodada
        round_votes = Counter()
        valid_judges_count = 0
        
        for model in JUDGE_MODELS:
            shuffled_pairs = _call_bulk_alignment_judge(model, messages, temperature)
            
            # 3. Mapeamento Reverso: Traduz os índices da lista embaralhada para os índices originais
            original_pairs = set()
            for s_gi, s_ri in shuffled_pairs:
                if 0 <= s_gi < len(gen_order) and 0 <= s_ri < len(real_order):
                    orig_gi = gen_order[s_gi]
                    orig_ri = real_order[s_ri]
                    original_pairs.add((orig_gi, orig_ri))
            
            for p in original_pairs:
                round_votes[p] += 1
                
            valid_judges_count += 1
            
        # 4. Avalia a maioria NA RODADA
        if valid_judges_count > 0:
            for pair, votes in round_votes.items():
                if votes > valid_judges_count / 2:  # Aceito pela maioria dos juízes
                    global_pair_counts[pair] += 1

    # 5. Avalia o consenso ENTRE RODADAS
    candidates = {
        pair
        for pair, count in global_pair_counts.items()
        if count >= MIN_ROUNDS_TO_ADVANCE
    }
    
    logger.info(
        "  [alignment] %d pares candidatos encontrados (filtro ≥ %d rodadas no lote)",
        len(candidates), MIN_ROUNDS_TO_ADVANCE,
    )
    return candidates