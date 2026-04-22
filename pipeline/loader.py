"""
Carregamento e extração de comentários dos JSONs de revisão.

Formato esperado (revisão humana, multiagente e agente único):
{
  "metadata": { "tcc_id": "TCC_002", ... },
  "corpo_do_trabalho": {
    "<secao>": {
      "revisor": [
        {
          "1": {
            "observacao_normativa": ["...", "..."],
            "observacao_semantica": ["...", "..."]
          }
        }
      ]
    }
  },
  "general": {
    "revisor": [{"1": {"observacao_normativa": [], "observacao_semantica": []}}]
  }
}
"""

from __future__ import annotations
import json
import logging
from pathlib import Path

from config import WORK_SECTIONS, GENERAL_SECTION

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# Tipos auxiliares
# ═══════════════════════════════════════════════════════════════════════════════

class ReviewComment:
    """Representa um único comentário com metadados de origem."""

    __slots__ = ("text", "section", "comment_type", "tcc_id")

    def __init__(
        self,
        text:         str,
        section:      str,
        comment_type: str,   # "normativo" | "semantico"
        tcc_id:       str,
    ) -> None:
        self.text         = text
        self.section      = section
        self.comment_type = comment_type
        self.tcc_id       = tcc_id

    def __repr__(self) -> str:
        return (
            f"ReviewComment(tcc={self.tcc_id!r}, "
            f"section={self.section!r}, type={self.comment_type!r}, "
            f"text={self.text[:60]!r})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Leitura de arquivos
# ═══════════════════════════════════════════════════════════════════════════════

def load_review_json(filepath: str) -> dict:
    """Carrega e retorna o dicionário completo de um JSON de revisão."""
    with open(filepath, encoding="utf-8") as f:
        return json.load(f)


def extract_tcc_id(review_data: dict) -> str:
    """Extrai o identificador do TCC dos metadados."""
    return review_data.get("metadata", {}).get("tcc_id", "unknown")


# ═══════════════════════════════════════════════════════════════════════════════
# Extração de comentários
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_from_revisor_block(
    revisor_list: list[dict],
    section_name: str,
    tcc_id:       str,
) -> tuple[list[ReviewComment], list[ReviewComment]]:
    """
    Percorre a lista de revisores e extrai comentários normativos e semânticos.

    O formato do campo 'revisor' é:
        [ { "1": { "observacao_normativa": [...], "observacao_semantica": [...] } } ]

    Returns
    -------
    (normative_comments, semantic_comments)
    """
    normative: list[ReviewComment] = []
    semantic:  list[ReviewComment] = []

    for reviewer_entry in revisor_list:
        for _reviewer_id, observations in reviewer_entry.items():
            for text in observations.get("observacao_normativa", []):
                if text and text.strip():
                    normative.append(
                        ReviewComment(text.strip(), section_name, "normativo", tcc_id)
                    )
            for text in observations.get("observacao_semantica", []):
                if text and text.strip():
                    semantic.append(
                        ReviewComment(text.strip(), section_name, "semantico", tcc_id)
                    )

    return normative, semantic


def extract_comments(
    review_data:     dict,
    sections:        list[str] | None = None,
    include_general: bool = True,
) -> tuple[list[ReviewComment], list[ReviewComment]]:
    """
    Extrai todos os comentários normativos e semânticos de um JSON de revisão.

    Parameters
    ----------
    review_data      : dicionário carregado do JSON
    sections         : lista de seções a processar; None = todas as canônicas
    include_general  : se True, processa também o bloco 'general'

    Returns
    -------
    (all_normative, all_semantic)
    """
    tcc_id   = extract_tcc_id(review_data)
    sections = sections or WORK_SECTIONS

    all_normative: list[ReviewComment] = []
    all_semantic:  list[ReviewComment] = []

    corpo = review_data.get("corpo_do_trabalho", {})

    for section_name in sections:
        section_data = corpo.get(section_name)
        if not section_data:
            continue
        revisor_list = section_data.get("revisor", [])
        norm, sem = _extract_from_revisor_block(revisor_list, section_name, tcc_id)
        all_normative.extend(norm)
        all_semantic.extend(sem)

    if include_general:
        general_data = review_data.get(GENERAL_SECTION, {})
        revisor_list = general_data.get("revisor", [])
        norm, sem = _extract_from_revisor_block(revisor_list, GENERAL_SECTION, tcc_id)
        all_normative.extend(norm)
        all_semantic.extend(sem)

    return all_normative, all_semantic


def extract_comments_by_section(
    review_data:  dict,
    comment_type: str = "normativo",
) -> dict[str, list[str]]:
    """
    Retorna { nome_secao: [texto1, texto2, ...] } para o tipo especificado.
    Útil para depuração e relatórios.
    """
    all_norm, all_sem = extract_comments(review_data)
    source = all_norm if comment_type == "normativo" else all_sem

    result: dict[str, list[str]] = {}
    for c in source:
        result.setdefault(c.section, []).append(c.text)
    return result


def summary(review_data: dict) -> dict:
    """
    Retorna contagens de comentários por seção e tipo.
    Útil para auditoria rápida do conteúdo de um JSON.
    """
    tcc_id = extract_tcc_id(review_data)
    norm, sem = extract_comments(review_data)

    section_counts: dict[str, dict] = {}
    for c in norm + sem:
        entry = section_counts.setdefault(c.section, {"normativo": 0, "semantico": 0})
        entry[c.comment_type] += 1

    return {
        "tcc_id":          tcc_id,
        "total_normativo": len(norm),
        "total_semantico": len(sem),
        "total":           len(norm) + len(sem),
        "por_secao":       section_counts,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Carregamento de pares (compatibilidade com versão anterior)
# ═══════════════════════════════════════════════════════════════════════════════

def load_pair(human_path: str, ai_path: str) -> dict:
    """
    Carrega o par (revisão humana, revisão de IA) e extrai todos os comentários.
    Mantido para compatibilidade com o Experimento Preliminar.

    Returns
    -------
    {
      "tcc_id"          : str,
      "human_normative" : list[str],
      "human_semantic"  : list[str],
      "ai_normative"    : list[str],
      "ai_semantic"     : list[str],
      "human_data"      : dict,
      "ai_data"         : dict,
    }
    """
    human_data = load_review_json(human_path)
    ai_data    = load_review_json(ai_path)

    tcc_id = extract_tcc_id(human_data)

    human_norm, human_sem = extract_comments(human_data)
    ai_norm,    ai_sem    = extract_comments(ai_data)

    return {
        "tcc_id":          tcc_id,
        "human_normative": [c.text for c in human_norm],
        "human_semantic":  [c.text for c in human_sem],
        "ai_normative":    [c.text for c in ai_norm],
        "ai_semantic":     [c.text for c in ai_sem],
        "human_data":      human_data,
        "ai_data":         ai_data,
    }


def discover_pairs(human_dir: str, ai_dir: str) -> list[dict]:
    """
    Varre os diretórios de revisões humanas e de IA e retorna pares
    cujos arquivos existem em ambos os diretórios.
    Mantido para compatibilidade com o Experimento Preliminar.

    Convenção de nomes:
        human_dir/TCC_001_human.json  ↔  ai_dir/TCC_001_ai.json
    """
    human_files = {
        f.stem.replace("_human", ""): str(f)
        for f in Path(human_dir).glob("*_human.json")
    }
    ai_files = {
        f.stem.replace("_ai", ""): str(f)
        for f in Path(ai_dir).glob("*_ai.json")
    }

    common_ids = sorted(set(human_files) & set(ai_files))

    if not common_ids:
        logger.warning(
            "[discover_pairs] Nenhum par encontrado em '%s' e '%s'. "
            "Verifique a convenção de nomes: *_human.json e *_ai.json",
            human_dir, ai_dir,
        )

    pairs = []
    for tcc_id in common_ids:
        pair = load_pair(human_files[tcc_id], ai_files[tcc_id])
        pairs.append(pair)

    logger.info("[discover_pairs] %d pares encontrados.", len(pairs))
    return pairs


# ═══════════════════════════════════════════════════════════════════════════════
# Carregamento de triplas (Experimentos 2 e 3)
# ═══════════════════════════════════════════════════════════════════════════════

def load_experiment_inputs(
    human_path:  str,
    multi_path:  str,
    single_path: str,
) -> dict:
    """
    Carrega os três JSONs (humano, multiagente, agente único) e extrai
    todos os comentários normativos e semânticos de cada revisão.

    Returns
    -------
    {
      "tcc_id"           : str,
      "human_normative"  : list[str],
      "human_semantic"   : list[str],
      "multi_normative"  : list[str],
      "multi_semantic"   : list[str],
      "single_normative" : list[str],
      "single_semantic"  : list[str],
      "human_data"       : dict,   ← JSON completo humano
      "multi_data"       : dict,   ← JSON completo multiagente
      "single_data"      : dict,   ← JSON completo agente único
    }
    """
    human_data  = load_review_json(human_path)
    multi_data  = load_review_json(multi_path)
    single_data = load_review_json(single_path)

    tcc_id = (
        extract_tcc_id(human_data)
        or Path(human_path).stem.replace("_human", "")
    )

    human_norm,  human_sem  = extract_comments(human_data)
    multi_norm,  multi_sem  = extract_comments(multi_data)
    single_norm, single_sem = extract_comments(single_data)

    result = {
        "tcc_id":           tcc_id,
        "human_normative":  [c.text for c in human_norm],
        "human_semantic":   [c.text for c in human_sem],
        "multi_normative":  [c.text for c in multi_norm],
        "multi_semantic":   [c.text for c in multi_sem],
        "single_normative": [c.text for c in single_norm],
        "single_semantic":  [c.text for c in single_sem],
        "human_data":       human_data,
        "multi_data":       multi_data,
        "single_data":      single_data,
    }

    logger.info(
        "[load_experiment_inputs] TCC=%s | "
        "human(N=%d, S=%d) | multi(N=%d, S=%d) | single(N=%d, S=%d)",
        tcc_id,
        len(result["human_normative"]),  len(result["human_semantic"]),
        len(result["multi_normative"]),  len(result["multi_semantic"]),
        len(result["single_normative"]), len(result["single_semantic"]),
    )
    return result


def discover_experiment_inputs(
    human_dir:  str,
    multi_dir:  str,
    single_dir: str,
) -> list[dict]:
    """
    Varre os três diretórios e retorna a lista de entradas para TCCs
    que possuem os três arquivos disponíveis simultaneamente.

    Convenção de nomes obrigatória:
        human_dir/TCC_001_human.json
        multi_dir/TCC_001_multi.json
        single_dir/TCC_001_single.json

    O prefixo (ex.: 'TCC_001') deve ser idêntico nos três arquivos.

    Returns
    -------
    Lista de dicionários, um por TCC, com todos os comentários extraídos.
    Retorna lista vazia se nenhum TCC completo for encontrado.
    """
    human_files = {
        f.stem.replace("_human",  ""): str(f)
        for f in Path(human_dir).glob("*_human.json")
    }
    multi_files = {
        f.stem.replace("_multi",  ""): str(f)
        for f in Path(multi_dir).glob("*_multi.json")
    }
    single_files = {
        f.stem.replace("_single", ""): str(f)
        for f in Path(single_dir).glob("*_single.json")
    }

    common_ids = sorted(
        set(human_files) & set(multi_files) & set(single_files)
    )

    # ── Diagnóstico de arquivos ausentes ─────────────────────────────────────
    only_human  = set(human_files)  - set(multi_files)  - set(single_files)
    only_multi  = set(multi_files)  - set(human_files)  - set(single_files)
    only_single = set(single_files) - set(human_files)  - set(multi_files)

    if only_human:
        logger.warning(
            "[discover_experiment_inputs] TCCs sem par em multi/single: %s",
            sorted(only_human),
        )
    if only_multi:
        logger.warning(
            "[discover_experiment_inputs] TCCs sem par em human/single: %s",
            sorted(only_multi),
        )
    if only_single:
        logger.warning(
            "[discover_experiment_inputs] TCCs sem par em human/multi: %s",
            sorted(only_single),
        )

    if not common_ids:
        logger.error(
            "[discover_experiment_inputs] Nenhum TCC encontrado com os "
            "três arquivos disponíveis.\n"
            "  human_dir : %s (%d arquivos)\n"
            "  multi_dir : %s (%d arquivos)\n"
            "  single_dir: %s (%d arquivos)\n"
            "  Verifique a convenção de nomes: "
            "*_human.json / *_multi.json / *_single.json",
            human_dir,  len(human_files),
            multi_dir,  len(multi_files),
            single_dir, len(single_files),
        )
        return []

    inputs = []
    for tcc_id in common_ids:
        try:
            entry = load_experiment_inputs(
                human_path=human_files[tcc_id],
                multi_path=multi_files[tcc_id],
                single_path=single_files[tcc_id],
            )
            inputs.append(entry)
        except Exception as exc:
            logger.error(
                "[discover_experiment_inputs] Erro ao carregar TCC=%s: %s",
                tcc_id, exc,
            )

    logger.info(
        "[discover_experiment_inputs] %d TCCs carregados com sucesso "
        "(de %d encontrados).",
        len(inputs), len(common_ids),
    )
    return inputs