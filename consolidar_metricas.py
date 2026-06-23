import os
import pandas as pd

def consolidar_metricas(pasta_raiz, arquivo_saida="consolidado_metricas.csv"):
    dados_combinados = []
    
    # 1. Varre a pasta raiz procurando pelas subpastas de data
    print("📂 Buscando arquivos e consolidando dados...")
    for item in os.listdir(pasta_raiz):
        caminho_subpasta = os.path.join(pasta_raiz, item)
        
        # Verifica se é uma pasta e se contém o arquivo CSV esperado
        if os.path.isdir(caminho_subpasta):
            caminho_csv = os.path.join(caminho_subpasta, "model_comparison.csv")
            
            if os.path.exists(caminho_csv):
                try:
                    # Lê o CSV daquela pasta específica
                    df = pd.read_csv(caminho_csv)
                    
                    # Adiciona uma coluna para sabermos de qual período (pasta) veio esse dado
                    df['periodo'] = item
                    
                    dados_combinados.append(df)
                except Exception as e:
                    print(f"⚠️ Erro ao ler {caminho_csv}: {e}")

    if not dados_combinados:
        print("❌ Nenhum arquivo 'model_comparison.csv' foi encontrado nas subpastas.")
        return

    # Junta todos os dados em um único DataFrame gigante
    df_total = pd.concat(dados_combinados, ignore_index=True)
    
    # 2. Define quais colunas são métricas numéricas para calcular as estatísticas
    # Ignora as colunas de texto (model, periodo) e contagens brutas se preferir
    colunas_metricas = ['precision', 'recall', 'f1', 'f_beta', 'roc_auc']
    
    print("📊 Calculando médias, melhores e piores resultados por modelo...")
    
    # Agrupa por 'model' e calcula as métricas agregadas
    df_resumo = df_total.groupby('model')[colunas_metricas].agg(['mean', 'max', 'min'])
    
    # Achata o cabeçalho multinível (ex: 'precision' + 'mean' vira 'precision_media')
    df_resumo.columns = [f"{col}_{traducao(stat)}" for col, stat in df_resumo.columns]
    df_resumo = df_resumo.reset_index()
    
    # 3. Salva o resultado final em um novo CSV
    df_resumo.to_csv(arquivo_saida, index=False, encoding='utf-8-sig')
    print(f"✅ Sucesso! Relatório consolidado salvo em: '{arquivo_saida}'")

def traducao(stat):
    """Auxiliar para deixar os nomes das colunas amigáveis em português."""
    mapa = {'mean': 'media', 'max': 'melhor', 'min': 'pior'}
    return mapa.get(stat, stat)

# --- CONFIGURAÇÃO ---
# Coloque aqui o caminho da pasta mãe (onde ficam as pastas "2019-01-01_2021-01-01", etc.)
PASTA_PRINCIPAL = "outputs"

# Executa o script
consolidar_metricas(PASTA_PRINCIPAL)
