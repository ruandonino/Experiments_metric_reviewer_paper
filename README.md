# Code Revisor Evaluation Pipeline (Exp 1.2)

An automated pipeline for evaluating AI-generated academic reviews (TCCs) using a committee of Large Language Models (LLMs). This project implements a two-stage alignment and evaluation process to compare AI reviews against human "gold standard" reviews.

## 🏗 Architecture & Data Flow

```text
data/human/*.json          data/ai/*.json
      │                          │
      └──────────┬───────────────┘
                 │
         pipeline/loader.py        ← reads & parses JSONs
                 │
         pipeline/prompts.py       ← builds LLM instructions
                 │
    ┌────────────▼────────────┐
    │  pipeline/alignment.py  │    ← Stage 1: many-to-many (Bulk Alignment)
    └────────────┬────────────┘
                 │ candidate pairs
    ┌────────────▼────────────┐
    │  pipeline/pairwise.py   │    ← Stage 2: pairwise validation (Majority Vote)
    └────────────┬────────────┘
                 │ validated alignments
         pipeline/metrics.py       ← computes SCR, Recall, Precision, Pseudo-Jaccard
                 │
    ┌────────────▼────────────────────────────────┐
    │  run_preliminary.py  →  optimal_config.json  │
    │  run_exp2.py         →  exp2_results.csv     │
    │  run_exp3.py         →  exp3_results.csv     │
    │  run_statistical_analysis.py → report.csv    │
    └─────────────────────────────────────────────┘
```

## 🧪 Experiments Summary

### 1. Preliminary Experiment (`run_preliminary.py`)
Optimizes hyperparameters (Prompting Technique and Temperature).
- **Techniques**: Rubric-Based (RB), Chain-of-Thought (CoT), Few-Shot (FS).
- **Metrics**: Stability (SCR), Confidence (CV), Accuracy (Acc).
- **Output**: `optimal_config.json`.

### 2. Normative Validation (`run_exp2.py`)
Evaluates reviews based on academic writing norms and ABNT standards.
- Compares **Multi-agent** vs **Single-agent** architectures.

### 3. Semantic Validation (`run_exp3.py`)
Evaluates reviews based on conceptual and methodological equivalence.
- Compares **Multi-agent** vs **Single-agent** architectures.

### 4. Statistical Analysis (`run_statistical_analysis.py`)
Applies Wilcoxon signed-rank tests and Vargha-Delaney Â₁₂ effect size to compare architectures.

## 🚀 Getting Started

### 1. Installation
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configuration
Create a `.env` file in the root directory:
```env
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=AIza...
ANTHROPIC_API_KEY=sk-ant-...
DASHSCOPE_API_KEY=...
```

### 3. Running the Pipeline
You can run individual experiments or the full suite:
```bash
# Run everything in order
python run_exp2.py  # (Example)
```

## 🛠 Development & Testing

This project uses `pytest` for unit testing and coverage reporting.

### Running Tests
```bash
# Set PYTHONPATH to include the project root
$env:PYTHONPATH="." 

# Run all tests
pytest tests/

# Run with coverage report
pytest --cov=pipeline tests/
```

### Test Suite Structure
- `tests/test_metrics.py`: Validation of mathematical formulas (Recall, Precision, A12, etc).
- `tests/test_loader.py`: JSON parsing and comment extraction logic.
- `tests/test_prompts.py`: LLM prompt construction for different techniques.
- `tests/test_alignment.py`: Mocked Stage 1 logic (Bulk alignment).
- `tests/test_pairwise.py`: Mocked Stage 2 logic (Pairwise vote).
- `tests/test_race_conditions.py`: Concurrency and result aggregation safety.

## 📊 Data Format
Reviews must be provided in JSON format with the following structure:
```json
{
  "metadata": { "tcc_id": "TCC_001" },
  "corpo_do_trabalho": {
    "introducao": {
      "revisor": [
        { "1": { "observacao_normativa": [...], "observacao_semantica": [...] } }
      ]
    }
  }
}
```
Refer to `data/` for examples.
