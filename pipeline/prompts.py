"""
Geração de prompts para os estágios do pipeline de alinhamento.

Técnicas suportadas: RB (Rubric-Based), CoT (Chain-of-Thought), FS (Few-Shot).
Cada função retorna mensagens no formato OpenAI/LiteLLM.
"""

from __future__ import annotations
import json


# ── Utilitários ───────────────────────────────────────────────────────────────

def _load_few_shot(path: str) -> list[dict]:
    """Carrega os exemplos anotados do arquivo JSON."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Strings base ──────────────────────────────────────────────────────────────

_SYSTEM_ALIGN_BASE = (
    "Você é um juiz especializado na avaliação de revisões acadêmicas. "
    "Sua tarefa é determinar se dois comentários de revisão abordam a mesma "
    "solicitação de correção. Responda APENAS com um JSON válido no formato: "
    '{"similar": true} ou {"similar": false}'
)

_SYSTEM_PAIRWISE_BASE = (
    "Você é um juiz especializado na avaliação de revisões acadêmicas. "
    "Classifique o nível de relacionamento semântico entre dois comentários. "
    "Responda APENAS com um JSON válido no formato: "
    '{"level": "<Nenhum|Fraco|Médio|Alto>"}'
)

_LEVELS_DESCRIPTION = (
    "Nenhum = sem sobreposição; "
    "Fraco = tema superficialmente relacionado, mas solicitações distintas; "
    "Médio = mesmo problema, diferenças de detalhe; "
    "Alto = semanticamente equivalentes."
)


# ── Alinhamento (Estágio 1) ───────────────────────────────────────────────────

def build_alignment_prompt(
    comment_gen: str,
    comment_real: str,
    technique: str,
    evaluation_type: str = "normativo",
    few_shot_path: str = "data/few_shot_examples.json",
) -> list[dict]:
    """
    Constrói o prompt de alinhamento muitos-para-muitos.

    Parameters
    ----------
    comment_gen     : comentário produzido pelo sistema de IA
    comment_real    : comentário da revisão humana (padrão-ouro)
    technique       : "RB" | "CoT" | "FS"
    evaluation_type : "normativo" | "semantico"
    """
    if evaluation_type == "normativo":
        context_label = "normativa (conformidade com normas de escrita acadêmica)"
    elif evaluation_type == "semantico":
        context_label = "semântica (equivalência conceitual/metodológica)"
    else:
        context_label = "geral (abrangendo TANTO conformidade com normas de escrita acadêmica QUANTO equivalência conceitual/metodológica)"

    user_base = (
        f"Contexto da avaliação: {context_label}\n\n"
        f"Comentário gerado pela IA:\n'''{comment_gen}'''\n\n"
        f"Comentário da revisão humana:\n'''{comment_real}'''\n\n"
    )

    # ── Rubric-Based ──────────────────────────────────────────────────────────
    if technique == "RB":
        system = (
            _SYSTEM_ALIGN_BASE + "\n\n"
            "## Rubrica\n"
            "- **Não similar** (false): comentários abordam solicitações distintas, "
            "sem sobreposição relevante.\n"
            "- **Similar** (true): ambos identificam a mesma solicitação de correção "
            f"{context_label.split('(')[0].strip()}, mesmo que redigidos de forma diferente.\n\n"
            "Avalie estritamente com base nesta rubrica."
        )
        user = user_base + 'Resposta JSON: {"similar": <true|false>}'

    # ── Chain-of-Thought ──────────────────────────────────────────────────────
    elif technique == "CoT":
        system = _SYSTEM_ALIGN_BASE
        user = (
            user_base
            + "Execute as etapas abaixo antes de responder:\n"
            "1. Identifique o ponto central do comentário da IA.\n"
            "2. Identifique o ponto central do comentário humano.\n"
            "3. Classifique o aspecto abordado em cada um (ex.: gramática, "
            "citação, metodologia, fundamentação teórica).\n"
            "4. Decida: ambos solicitam a mesma correção?\n\n"
            'Resposta JSON: {"similar": <true|false>}'
        )

    # ── Few-Shot ──────────────────────────────────────────────────────────────
    elif technique == "FS":
        examples = _load_few_shot(few_shot_path)
        shots = "\n".join(
            f"---\n"
            f"Comentário IA: '''{ex['comment_gen']}'''\n"
            f"Comentário humano: '''{ex['comment_real']}'''\n"
            f"Resposta: {{\"similar\": {'true' if ex['similar'] else 'false'}}}"
            for ex in examples[:3]
        )
        system = _SYSTEM_ALIGN_BASE
        user = (
            "Exemplos de calibração (de trabalhos distintos do avaliado):\n\n"
            + shots
            + "\n\n---\nAgora avalie o par abaixo:\n\n"
            + user_base
            + 'Resposta JSON: {"similar": <true|false>}'
        )

    else:
        raise ValueError(f"Técnica de prompting desconhecida: '{technique}'")

    return [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]


# ── Avaliação Pareada (Estágio 2) ─────────────────────────────────────────────

def build_pairwise_prompt(
    comment_gen: str,
    comment_real: str,
    technique: str,
    evaluation_type: str = "normativo",
    few_shot_path: str = "data/few_shot_examples.json",
) -> list[dict]:
    """
    Constrói o prompt de avaliação pareada (Pairwise Evaluation).
    Classifica o nível: Nenhum | Fraco | Médio | Alto.
    """
    if evaluation_type == "normativo":
        context_label = "normativa"
    elif evaluation_type == "semantico":
        context_label = "semântica/conceitual"
    else:
        context_label = "geral (normativa e semântica/conceitual)"

    user_base = (
        f"Contexto: avaliação de equivalência {context_label}.\n\n"
        f"Comentário A (gerado pela IA):\n'''{comment_gen}'''\n\n"
        f"Comentário B (revisão humana):\n'''{comment_real}'''\n\n"
    )

    # ── Rubric-Based ──────────────────────────────────────────────────────────
    if technique == "RB":
        rubric = (
            "## Rubrica de Relacionamento Semântico\n"
            "| Nível  | Critério |\n"
            "|--------|----------|\n"
            "| Nenhum | Sem sobreposição de aspecto ou solicitação. |\n"
            "| Fraco  | Tema tangencialmente similar; solicitações distintas. |\n"
            "| Médio  | Identificam o mesmo problema com diferença de detalhe ou formulação. |\n"
            f"| Alto   | Semanticamente equivalentes na solicitação {context_label}. |\n"
        )
        system = _SYSTEM_PAIRWISE_BASE + "\n\n" + rubric
        user = user_base + 'Resposta JSON: {"level": "<Nenhum|Fraco|Médio|Alto>"}'

    # ── Chain-of-Thought ──────────────────────────────────────────────────────
    elif technique == "CoT":
        system = _SYSTEM_PAIRWISE_BASE
        user = (
            user_base
            + "Raciocine passo a passo:\n"
            "1. Qual a solicitação central do Comentário A?\n"
            "2. Qual a solicitação central do Comentário B?\n"
            f"3. Eles identificam o mesmo problema {context_label}?\n"
            f"4. Qual o grau de sobreposição? ({_LEVELS_DESCRIPTION})\n\n"
            'Resposta JSON: {"level": "<Nenhum|Fraco|Médio|Alto>"}'
        )

    # ── Few-Shot ──────────────────────────────────────────────────────────────
    elif technique == "FS":
        examples = _load_few_shot(few_shot_path)
        shots = "\n".join(
            f"---\n"
            f"Comentário A: '''{ex['comment_gen']}'''\n"
            f"Comentário B: '''{ex['comment_real']}'''\n"
            f"Nível: {ex.get('level', 'Médio')}"
            for ex in examples[:3]
        )
        system = _SYSTEM_PAIRWISE_BASE
        user = (
            "Exemplos de calibração:\n\n"
            + shots
            + "\n\n---\nAvalie o par abaixo:\n\n"
            + user_base
            + 'Resposta JSON: {"level": "<Nenhum|Fraco|Médio|Alto>"}'
        )

    else:
        raise ValueError(f"Técnica de prompting desconhecida: '{technique}'")

    return [
        {"role": "system", "content": system},
        {"role": "user",   "content": user},
    ]