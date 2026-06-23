
import os
import pandas as pd

def consolidar_e_encontrar_melhor(pasta_raiz, arquivo_saida="melhores_modelos_por_pasta.csv", parametro_chave="f1"):
    dados_combinados = []
    
    print("📂 Buscando arquivos e consolidando dados...")
    for item in os.listdir(pasta_raiz):
        caminho_subpasta = os.path.join(pasta_raiz, item)
        
        if os.path.isdir(caminho_subpasta):
            caminho_csv = os.path.join(caminho_subpasta, "model_comparison.csv")
            
            if os.path.exists(caminho_csv):
                try:
                    df = pd.read_csv(caminho_csv)
                    # Guarda o nome da pasta (período) neste registro
                    df['pasta_origem'] = item
                    dados_combinados.append(df)
                except Exception as e:
                    print(f"⚠️ Erro ao ler {caminho_csv}: {e}")

    if not dados_combinados:
        print("❌ Nenhum arquivo 'model_comparison.csv' foi encontrado.")
        return

    # Une todos os dados de todas as pastas
    df_total = pd.concat(dados_combinados, ignore_index=True)
    
    # Reorganiza as colunas para colocar a pasta logo no começo (estética)
    colunas = ['model', 'pasta_origem'] + [c for c in df_total.columns if c not in ['model', 'pasta_origem']]
    df_total = df_total[colunas]
    
    # Salva o arquivo com o mapeamento completo (Modelo + Pasta + Métricas)
    df_total.to_csv(arquivo_saida, index=False, encoding='utf-8-sig')
    print(f"✅ Arquivo completo salvo em: '{arquivo_saida}'\n")
    
    # --- ANÁLISE DO MELHOR ---
    print(f"🏆 --- RAIO-X: O melhor período de cada modelo (Baseado em {parametro_chave}) ---")
    
    # Para cada modelo único, encontra a linha que tem o maior valor do parametro_chave
    modelos_unicos = df_total['model'].unique()
    
    for modelo in modelos_unicos:
        df_modelo = df_total[df_total['model'] == modelo]
        
        # Encontra o índice do maior valor da métrica escolhida
        idx_melhor = df_modelo[parametro_chave].idxmax()
        melhor_registro = df_modelo.loc[idx_melhor]
        
        print(f"🤖 Modelo: {modelo}")
        print(f"   📂 Melhor Pasta: {melhor_registro['pasta_origem']}")
        print(f"   📊 Métricas ➔ F1-Score: {melhor_registro['f1']:.4f} | ROC-AUC: {melhor_registro['roc_auc']:.4f} | Precision: {melhor_registro['precision']:.4f}")
        print("-" * 60)

# --- CONFIGURAÇÃO ---
PASTA_PRINCIPAL = "outputs"
# Executa o script
# Se quiser mudar o critério de 'melhor' para roc_auc, mude o parametro_chave para "roc_auc"
consolidar_e_encontrar_melhor(PASTA_PRINCIPAL, parametro_chave="f1")