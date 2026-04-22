import pandas as pd
import numpy as np
import os
from pipeline.metrics import wilcoxon_test, vargha_delaney_a12

def format_pt_br(val):
    """Formata para o padrão brasileiro (vírgula decimal)."""
    if isinstance(val, (int, float)):
        return f"{val:.3f}".replace('.', ',')
    return val

def get_stats(df, metric_name):
    """Calcula média, p-valor e A12 para uma métrica específica."""
    single_scores = df[df['architecture'] == 'single'][metric_name].values
    multi_scores = df[df['architecture'] == 'multi'][metric_name].values
    
    if len(single_scores) == 0 or len(multi_scores) == 0:
        return 0, 0, 1.0, 0.5
    
    mean_single = np.mean(single_scores)
    mean_multi = np.mean(multi_scores)
    
    # Testes estatísticos do pipeline
    p_val = wilcoxon_test(multi_scores, single_scores)['p_value']
    a12 = vargha_delaney_a12(multi_scores, single_scores)
    
    return mean_single, mean_multi, p_val, a12

def generate_table_3():
    """Gera a tabela dos Experimentos 2 e 3 (Normativa e Semântica)."""
    # Ficheiros reais gerados pelo seu run_exp2.py
    files = {
        "Sobreposição Normativa": "results/exp2_normative_results.csv",
        "Sobreposição Semântica": "results/exp3_semantic_results.csv"
    }
    
    metrics = ["recall", "precision", "pseudo_jaccard"]
    rows = []
    
    # Processamento de cada dimensão
    all_data = {}
    for dim_label, path in files.items():
        if not os.path.exists(path):
            print(f"Aviso: {path} não encontrado.")
            continue
        
        df = pd.read_csv(path)
        all_data[dim_label] = df
        
        for m in metrics:
            m_s, m_m, p, a = get_stats(df, m)
            rows.append({
                "Dimensão": dim_label,
                "Métrica": m.capitalize(),
                "Agente Único": format_pt_br(m_s),
                "Multiagente": format_pt_br(m_m),
                "p-valor": "< 0,001" if p < 0.001 else format_pt_br(p),
                "A12": format_pt_br(a)
            })

    # --- Síntese Geral ---
    # Concatena os resultados de ambos os ficheiros para a estatística global
    if len(all_data) == 2:
        df_gen = pd.concat(all_data.values())
        for m in metrics:
            m_s, m_m, p, a = get_stats(df_gen, m)
            rows.append({
                "Dimensão": "Síntese Geral",
                "Métrica": m.capitalize(),
                "Agente Único": format_pt_br(m_s),
                "Multiagente": format_pt_br(m_m),
                "p-valor": "< 0,001" if p < 0.001 else format_pt_br(p),
                "A12": format_pt_br(a)
            })

    final_df = pd.DataFrame(rows)
    final_df.to_csv("results/tabela_3_exp2_exp3_FINAL.csv", index=False, sep=';')
    print("✓ Tabela 3 (Exp 2 e 3) gerada em results/tabela_3_exp2_exp3_FINAL.csv")

def generate_table_2_preliminary():
    """Processa o ficheiro exp_preliminary_results.csv."""
    path = "results/exp_preliminary_results.csv"
    if not os.path.exists(path):
        return
    
    df = pd.read_csv(path)
    # Ordena conforme o TCC (RB, CoT, FS) e Temperaturas
    tech_order = {"RB": 0, "CoT": 1, "FS": 2}
    df['rank'] = df['technique'].map(tech_order)
    df = df.sort_values(['rank', 'temperature'])
    
    # Formata conforme a tabela LaTeX
    df['scr'] = df['scr'].apply(format_pt_br)
    df['cv_pj'] = df['cv_pj'].apply(format_pt_br)
    df['acc'] = df['acc'].apply(format_pt_br)
    
    table2 = df[['technique', 'temperature', 'scr', 'cv_pj', 'acc']]
    table2.to_csv("results/tabela_2_preliminar_FINAL.csv", index=False, sep=';')
    print("✓ Tabela 2 (Preliminar) gerada em results/tabela_2_preliminar_FINAL.csv")

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    generate_table_2_preliminary()
    generate_table_3()