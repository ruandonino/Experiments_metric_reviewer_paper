# check_data.py
from pipeline.loader import discover_experiment_inputs

inputs = discover_experiment_inputs("data/human", "data/ai_multi", "data/ai_single")
print(f"TCCs encontrados com os 3 arquivos: {len(inputs)}\n")

for entry in inputs:
    print(f"TCC: {entry['tcc_id']}")
    print(f"  Normativo  | human={len(entry['human_normative'])} | multi={len(entry['multi_normative'])} | single={len(entry['single_normative'])}")
    print(f"  Semantico  | human={len(entry['human_semantic'])}  | multi={len(entry['multi_semantic'])}  | single={len(entry['single_semantic'])}\n")