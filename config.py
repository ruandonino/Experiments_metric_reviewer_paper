"""
Configurações globais compartilhadas por todos os experimentos.
"""

from __future__ import annotations
import os
from dotenv import load_dotenv

load_dotenv()

# ── Chaves de API ─────────────────────────────────────────────────────────────
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY", "")
GOOGLE_API_KEY    = os.getenv("GOOGLE_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
DASHSCOPE_API_KEY   = os.getenv("DASHSCOPE_API_KEY", "")

os.environ["DASHSCOPE_API_BASE"] = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

# ── Modelos do comitê de juízes ───────────────────────────────────────────────
JUDGE_MODELS = [
    "gpt-4o-mini",
    "gemini/gemma-3-27b-it",
#    "claude-3-5-sonnet-20241022",
    "dashscope/qwen3.5-flash",
]

# ── Fatores do Experimento Preliminar ─────────────────────────────────────────
PROMPTING_TECHNIQUES  = ["RB", "CoT", "FS"]
TEMPERATURES          = [0, 0.25, 0.5, 0.75, 1.0]
N_REPETITIONS         = 2                          # R = 5
N_PRELIMINARY_PAPERS  = 1                          # TCCs amostrados

# ── Parâmetros do pipeline de alinhamento ─────────────────────────────────────
N_ALIGNMENT_ROUNDS    = 3
MIN_ROUNDS_TO_ADVANCE = 2
DEFAULT_MIN_MODELS_TO_VALIDATE = 2
RANDOM_SEED           = 42

# ── Limiar de similaridade aceito no voto de maioria ─────────────────────────
ACCEPTED_SIMILARITY = {"Médio", "Alto"}

# ── Seções que compõem o corpo do trabalho (ordem canônica) ──────────────────
WORK_SECTIONS = [
    "titulo",
    "resumo",
    "introducao",
    "revisao_bibliografica",
    "metodologia",
    "resultados",
    "conclusao",
    "referencias",
]

# ── Campo de revisão geral (fora das seções) ──────────────────────────────────
GENERAL_SECTION = "general"

# ── Caminhos ─────────────────────────────────────────────────────────────────
HUMAN_DIR      = "data/human"     # JSONs das revisões humanas
AI_DIR         = "data/ai_multi"        # JSONs das revisões de IA
FEW_SHOT_PATH  = "data/few_shot_examples.json"
RESULTS_DIR    = "results"
REFERENCE_DIR  = "data/reference"