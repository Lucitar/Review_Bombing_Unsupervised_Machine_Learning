import os
import csv

def comparar_coluna_csv(pasta_a, pasta_b, nome_coluna):
    arquivos_a = [f for f in os.listdir(pasta_a) if f.endswith('.csv')]
    
    print(f"--- Comparando a coluna '{nome_coluna}' entre '{pasta_a}' e '{pasta_b}' ---\n")
    
    for arquivo in arquivos_a:
        caminho_a = os.path.join(pasta_a, arquivo)
        caminho_b = os.path.join(pasta_b, arquivo)
        
        if not os.path.exists(caminho_b):
            print(f"⚠️ Arquivo [{arquivo}] existe apenas na Pasta A.\n")
            continue
            
        print(f"📄 Analisando arquivo: {arquivo}")
        tem_diferenca = False
        
        # Abrimos ambos os arquivos para leitura simultânea
        with open(caminho_a, 'r', encoding='utf-8') as f_a, open(caminho_b, 'r', encoding='utf-8') as f_b:
            reader_a = csv.DictReader(f_a)
            reader_b = csv.DictReader(f_b)
            
            # Verifica se a coluna informada realmente existe no cabeçalho
            if nome_coluna not in reader_a.fieldnames or nome_coluna not in reader_b.fieldnames:
                print(f"  ❌ Erro: A coluna '{nome_coluna}' não foi encontrada neste arquivo.")
                print("-" * 50)
                continue
            
            # Comparamos linha por linha usando a função zip
            # O enumerate começa em 2 porque a linha 1 costuma ser o cabeçalho
            for idx, (linha_a, linha_b) in enumerate(zip(reader_a, reader_b), start=2):
                valor_a = linha_a[nome_coluna]
                valor_b = linha_b[nome_coluna]
                
                if valor_a != valor_b:
                    tem_diferenca = True
                    print(f"  ⚡ Diferença na Linha {idx}:")
                    print(f"    Pasta A ➔ {valor_a}")
                    print(f"    Pasta B ➔ {valor_b}")
                    
        if not tem_diferenca:
            print(f"  ✅ Todos os valores da coluna '{nome_coluna}' são idênticos.")
        print("-" * 50)

# --- CONFIGURAÇÃO ---
PASTA_ORIGEM = "../data"
PASTA_DESTINO = "../data_updated_ground"

# INSIRA AQUI O NOME EXATO DA COLUNA QUE VOCÊ QUER COMPARAR
COLUNA_ALVO = "label"  # Ex: "Preço", "Status", "ID", etc.

# Executa a função
comparar_coluna_csv(PASTA_ORIGEM, PASTA_DESTINO, COLUNA_ALVO)