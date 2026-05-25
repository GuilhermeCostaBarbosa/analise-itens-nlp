import pandas as pd
import re
from sentence_transformers import SentenceTransformer, util

# =========================================================
# ⚙️ ÁREA DE CONFIGURAÇÃO (O Utilizador pode modificar aqui!)
# =========================================================
# Adicione ou remova palavras destas listas conforme a necessidade do seu hospital:

# Palavras que indicam que o item é uma roupa/uniforme (para extrair o tamanho P, M, 42, etc.)
PALAVRAS_UNIFORME = ['calca', 'camisa', 'blusa', 'blazer', 'jaleco', 'uniforme', 'sapato', 'avental', 'luva']

# Unidades de medida padrão que o sistema deve procurar
UNIDADES_MEDIDA = ['mm', 'ml', 'mg', 'cm', 'pol', 'l', 'g', 'kg', 'v', 'w']

# =========================================================
# (A partir daqui, é o motor do sistema. Não precisa de mexer!)
# =========================================================

print("A ler os dados do SAP...")
df = pd.read_excel("../data/teste_compra2.xlsx")
df = df[df['Material'].notnull()] 

df['Material'] = pd.to_numeric(df['Material'], errors='coerce').fillna(0).astype(int).astype(str)

print("A limpar os caracteres sujos do SAP...")
df['Texto Limpo'] = df['Texto breve'].astype(str)
df['Texto Limpo'] = df['Texto Limpo'].str.replace('"', '', regex=False)
df['Texto Limpo'] = df['Texto Limpo'].str.replace("'", "", regex=False)
df['Texto Limpo'] = df['Texto Limpo'].str.replace("‡?", "çã", regex=False) 
df['Texto Limpo'] = df['Texto Limpo'].str.replace(r'^[\(\d\.\)]+\s*', '', regex=True)

print("A carregar o modelo de IA e a gerar grupos semânticos...")
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
textos_unicos = df['Texto Limpo'].dropna().unique().tolist()
embeddings = model.encode(textos_unicos, convert_to_tensor=True)
clusters = util.community_detection(embeddings, min_community_size=1, threshold=0.85)

mapa_grupo_ia = {}
for cluster in clusters:
    nome_referencia = textos_unicos[cluster[0]] 
    for item_idx in cluster:
        mapa_grupo_ia[textos_unicos[item_idx]] = nome_referencia

df['Grupo_IA'] = df['Texto Limpo'].map(mapa_grupo_ia)

# ==========================================
# O Regex "Especialista" Dinâmico
# ==========================================
# Transformamos a lista de medidas da configuração numa regra de Regex
# Junta as medidas com a barra vertical (|) que significa "OU" no Regex
str_medidas = '|'.join(UNIDADES_MEDIDA) 

def extrair_medida_ou_regra(texto):
    texto_lower = str(texto).lower()
    
    # Regra 1: Dietas (Mantém o padrão numérico das dietas)
    match_dieta = re.search(r'(\d{2}\.\d{2}\.\d{2}\.\d{3})', texto_lower)
    if match_dieta:
        return f"dieta_{match_dieta.group(1)}"
        
    # Regra 2: Uniformes (Usa a lista da Área de Configuração!)
    if any(kw in texto_lower for kw in PALAVRAS_UNIFORME):
        match_tamanho = re.search(r'\b(n\.?\s*\d+|\d{2,4}|p|m|g|gg|xg)\b', texto_lower)
        if match_tamanho:
            return f"tamanho_{match_tamanho.group(1)}"
            
    # Regra 3: Medidas Normais (Usa a lista de medidas da Área de Configuração!)
    match_medida = re.search(rf'(\d+(?:x\d+)+|\d+/\d+|\d+(?:[.,]\d+)?\s*(?:{str_medidas}))', texto_lower)
    if match_medida:
        return match_medida.group(1)
        
    return "sem_medida_especifica"

df['Medida_Exata'] = df['Texto Limpo'].apply(extrair_medida_ou_regra)

df['Agrupados'] = df['Grupo_IA'] + " | " + df['Medida_Exata']

# ==========================================
# Agregação, Relatório e Saneamento Inteligente
# ==========================================
df['Cod_agrupados'] = list(zip(df['Material'], df['Fornecedor/centro fornecedor'], df['Centro']))

print("A gerar o relatório final e a calcular variações de preço...")
relatorio = df.groupby('Agrupados').agg({
    'Qtd.na UnidGestEstoq': 'sum',
    'Preço líquido': ['mean', 'min', 'max'],
    'Material': ['count', 'nunique'],
    'Cod_agrupados': lambda x: " | ".join([f"Cod:{cod} - C.Custo:{centro} - Forn:{forn}" for cod, forn, centro in set(x)])
})

relatorio.columns = ['_'.join(col).strip() for col in relatorio.columns.values]

# Calcula variação de preço
relatorio['Variacao_Preco_%'] = ((relatorio['Preço líquido_max'] / relatorio['Preço líquido_min'].replace(0, 0.01)) - 1) * 100

def status_saneamento(row):
    if row['Material_nunique'] == 1:
        return "1. Ok - Cadastro Único"
    elif row['Variacao_Preco_%'] > 200:
        return "3. Revisão Manual - Preços Absurdos"
    else:
        return "2. Ação Imediata - Duplicata Confirmada!"

relatorio['Status'] = relatorio.apply(status_saneamento, axis=1)
relatorio = relatorio.sort_values(by=['Status', 'Material_nunique'], ascending=[True, False])
df_duplicatas = relatorio[relatorio['Material_nunique'] > 1]

print("A exportar para Excel...")
with pd.ExcelWriter("relatorio_saneamento_inteligente.xlsx") as writer:
    df_duplicatas.to_excel(writer, sheet_name="Ação - Apenas Duplicatas")
    relatorio.to_excel(writer, sheet_name="Base Completa")

print("Sucesso! Código executado com perfeição.")