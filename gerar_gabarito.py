import json
import os

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================
# Caminhos dos arquivos de dados
AI_FILE = "data/ai_multi/TCC_CCO-7-Douglas_silva_ai.json"
HUMAN_FILE = "data/human/TCC_CCO-7-Douglas_silva_human.json"
OUTPUT_FILE = "reference_geral.json"
# =============================================================================

def extrair_todos_comentarios(json_data: dict) -> list[str]:
    """
    Extrai observações normativas e semânticas de todas as seções,
    mantendo a ordem (Normativos primeiro, depois Semânticos).
    """
    normativos = []
    semanticos = []
    
    # Lista de seções para percorrer (Corpo + General)
    secoes = list(json_data.get("corpo_do_trabalho", {}).values())
    secoes.append(json_data.get("general", {}))
    
    for secao in secoes:
        if not secao:
            continue
        revisores = secao.get("revisor", [])
        for revisor_obj in revisores:
            for rev_id, rev_dados in revisor_obj.items():
                # Coleta normativos desta seção
                normativos.extend(rev_dados.get("observacao_normativa", []))
                # Coleta semânticos desta seção
                semanticos.extend(rev_dados.get("observacao_semantica", []))
                
    # Retorna a união (Importante: a ordem deve bater com o run_preliminary.py)
    return normativos + semanticos

def gerar_referencia_geral():
    # Carrega os arquivos
    if not os.path.exists(AI_FILE) or not os.path.exists(HUMAN_FILE):
        print(f"❌ Erro: Arquivos não encontrados.\nAI: {AI_FILE}\nHuman: {HUMAN_FILE}")
        return

    with open(AI_FILE, "r", encoding="utf-8") as f:
        ai_data = json.load(f)
    with open(HUMAN_FILE, "r", encoding="utf-8") as f:
        human_data = json.load(f)

    # ID do TCC para a chave do JSON
    tcc_id = human_data.get("metadata", {}).get("tcc_id", "TCC_CCO-7-Douglas_silva")

    # Extrai as listas unificadas
    ai_all = extrair_todos_comentarios(ai_data)
    human_all = extrair_todos_comentarios(human_data)

    n_ai = len(ai_all)
    n_hum = len(human_all)

    combinacoes = []
    print(f"[{tcc_id}] Gerando gabarito GERAL (Normativo + Semântico)...")
    print(f"Total na matriz: {n_ai} comentários IA x {n_hum} Humanos.")

    for ai_idx in range(n_ai):
        for hum_idx in range(n_hum):
            # Lógica de similaridade automática para teste inicial:
            # Diagonal = Alto, Vizinhos = Médio, Resto = Nenhum
            if ai_idx == hum_idx:
                sim = "Alto"
            elif abs(ai_idx - hum_idx) == 1:
                sim = "Médio"
            else:
                sim = "Nenhum"

            combinacoes.append({
                "ai_idx": ai_idx,
                "human_idx": hum_idx,
                "ai_text": ai_all[ai_idx],
                "human_text": human_all[hum_idx],
                "similarity": sim
            })

    # Estrutura final do JSON
    reference = {
        tcc_id: combinacoes
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(reference, f, indent=4, ensure_ascii=False)
    
    print(f"✅ Gabarito GERAL gerado com sucesso em '{OUTPUT_FILE}'!")

if __name__ == "__main__":
    gerar_referencia_geral()