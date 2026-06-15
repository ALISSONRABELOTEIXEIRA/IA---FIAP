import pandas as pd
import sqlite3

from matplotlib import pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder


### PAPELINE ###
# 1. Obtenção dos dados
# 2. Limpeza inicial
# 3. Análise exploratória dos dados
# 4. Definição de X e y
# 5. Separação treino/teste
# 6. Pré-processamento
# 7. Treinamento do modelo
# 8. Avaliação
# 9. Ajuste de hiperparâmetros
# 10. Modelo final
# 11. Salvamento/deploy





# ============================================================
# . OBTENÇÃO DOS DADOS
# ============================================================
df = pd.read_excel("dataset.xlsx")


# ============================================================
# . LIMPEZA INICIAL DOS DADOS
# ============================================================
df.info()

df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")

for col in df.select_dtypes(include=["object", "string"]):
    df[col] = df[col].str.lower()

print()

# ============================================================
# . ANÁLISE EXPLORATÓRIA DOS DADOS - EDA
# ============================================================

colunas_categoricas = [
    "cultura",
    "região",
    "tipo_de_solo",
    "irrigação",
    "cultura_anterior"
]

colunas_numericas = [
    "umidade_solo_%",
    "ph_solo",
    "precipitação_mm",
    "temperatura_c",
    "fertilizante_usado_kg",
    "pesticidas_usados_kg",
    "densidade_de_plantio(plantas/m²)"
]

# --- Visualiza a distribuição das variáveis numéricas
if len(colunas_numericas) > 0:
    df[colunas_numericas].hist(figsize=(14, 10), bins=20)
    plt.suptitle("Distribuição das variáveis numéricas")
    plt.tight_layout()
    plt.show()

# --- Identifica possíveis outliers nas variáveis numéricas usando boxplots
for col in colunas_numericas:
    plt.figure(figsize=(8, 4))
    df.boxplot(column=col)
    plt.title(f"Boxplot - {col}")
    plt.ylabel(col)
    plt.show()

# --- Calcula e exibe a matriz de correlação entre variáveis numéricas
if len(colunas_numericas) > 1:
    correlacao = df[colunas_numericas].corr()

    plt.figure(figsize=(12, 8))
    sns.heatmap(correlacao, annot=True, fmt=".2f")
    plt.title("Matriz de correlação")
    plt.show()

# --- Mostra a frequência de cada categoria nas variáveis categóricas
for col in colunas_categoricas:
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x=col)
    plt.title(f"Distribuição de {col}")
    plt.xlabel(col)
    plt.ylabel("Quantidade")
    plt.xticks(rotation=45)
    plt.show()    

# --- Compara a produtividade média para cada categoria das variáveis categóricas
for col in colunas_categoricas:
    plt.figure(figsize=(10, 5))
    sns.barplot(data=df, x=col, y="produtividade_ton_por_ha")
    plt.title(f"Produtividade média por {col}")
    plt.xlabel(col)
    plt.ylabel("Produtividade média")
    plt.xticks(rotation=45)
    plt.show()


# ============================================================
# . PRÉ-PROCESSAMENTO DOS DADOS
# ============================================================

onehot_encoder = OneHotEncoder(sparse_output=False)
onehot_encoded = onehot_encoder.fit_transform(df[colunas_categoricas])
encoded_columns = onehot_encoder.get_feature_names_out(colunas_categoricas)
onehot_df = pd.DataFrame(onehot_encoded, columns=encoded_columns, index=df.index)


df = pd.concat([df, onehot_df], axis=1)
df = df.drop(columns=colunas_categoricas)



scaler_standard = StandardScaler()
X_scaled = scaler_standard.fit_transform(df[colunas_numericas])

df_scaled = pd.DataFrame(X_scaled,
                        columns=colunas_numericas,
                        index=df.index)

df_modelo = pd.concat([df_scaled, df.drop(columns=colunas_numericas)],axis=1)


# ============================================================
# . ARMAZENAMENTO DOS DADOS NO BANCO SQLITE
# ============================================================


conexao = sqlite3.connect("banco.db")

df_modelo.to_sql(
    "dados_agricolas",
    conexao,
    if_exists="replace",
    index=False
)

resultado = pd.read_sql_query(
    "SELECT * FROM dados_agricolas",
    conexao
)

#print(resultado)

conexao.close()

# ============================================================
# . MODELAGEM E TREINAMENTO
# ============================================================
# ============================================================
# . MODELO PARA PREVER PRODUTIVIDADE
# ============================================================
# ------------------------------------------------------------
# . DEFINIÇÃO DAS VARIÁVEIS X E y
# ------------------------------------------------------------
X_prod = resultado.drop("produtividade_ton_por_ha", axis=1)
y_prod = resultado["produtividade_ton_por_ha"]


# ------------------------------------------------------------
# . SEPARAÇÃO ENTRE TREINO E TESTE
# ------------------------------------------------------------
X_train_prod, X_test_prod, y_train_prod, y_test_prod = train_test_split(X_prod, y_prod, test_size=0.2, random_state=42)


# ------------------------------------------------------------
# . TREINAMENTO E AVALIAÇÃO - REGRESSÃO LINEAR
# ------------------------------------------------------------
print()
print()

print("REGRESSÃO LINEAR = PRODUTIVIDADE")


modelo_lr_prod = LinearRegression()
modelo_lr_prod.fit(X_train_prod, y_train_prod)
r2_lr_prod = modelo_lr_prod.score(X_test_prod, y_test_prod)
print("R2 Regressão linear - PRODUTIVIDADE:", r2_lr_prod)
print()

# ------------------------------------------------------------
# . TREINAMENTO E AVALIAÇÃO - RANDOM FOREST REGRESSOR
# ------------------------------------------------------------

print("RANDOM FOREST REGRESSOR = PRODUTIVIDADE")


modelo_rf_prod = RandomForestRegressor(random_state=42)
modelo_rf_prod.fit(X_train_prod, y_train_prod)
r2_rf_prod = modelo_rf_prod.score(X_test_prod, y_test_prod)
print("R2 Radom Forest Regressor - PRODUTIVIDADE:", r2_rf_prod)
print()

# ------------------------------------------------------------
# . TREINAMENTO E AVALIAÇÃO - RIDGE
# ------------------------------------------------------------

print("RIDGE = PRODUTIVIDADE")

model_ridge_prod = Ridge(alpha=1.0)
model_ridge_prod.fit(X_train_prod, y_train_prod)
r2_ridge_prod = model_ridge_prod.score(X_test_prod, y_test_prod)
print("R2 Ridge - PRODUTIVIDADE:", r2_ridge_prod)


print()
print("############################################################")
print()
print()

#
#
#
#
#

# ============================================================
# . GERAÇÃO DE PREVISÕES
# ============================================================


def coletar_dados_usuario():
    print("\n===== INSIRA OS DADOS DO NOVO CENÁRIO =====")

    umidade_solo = float(input("Umidade do solo %: "))
    ph_solo = float(input("pH do solo: "))

    precipitacao_mm = float(input("Precipitação em mm: "))
    temperatura_c = float(input("Temperatura em °C: "))
    fertilizante_usado_kg = float(input("Fertilizante usado em kg: "))
    pesticidas_usados_kg = float(input("Pesticidas usados em kg: "))
    densidade_de_plantio = int(input("Densidade de plantio plantas/m²: "))



    opcoes_cultura = ["arroz", "cevada", "milho", "trigo"]
    cultura = input("Cultura [opções: arroz, cevada, milho, trigo]: ").strip().lower()
    print()

    while cultura not in opcoes_cultura:
        print("Opção inválida. Escolha entre:", opcoes_cultura)
        cultura = input("Cultura [opções: arroz, cevada, milho, trigo]: ").strip().lower()
      

    opcoes_regiao = ["região_a", "região_b", "região_c", "região_d"]
    regiao = input("Região [opções: região_a, região_b, região_c, região_d]: ").strip().lower()

    while regiao not in opcoes_regiao:
        print("Opção inválida. Escolha entre:", opcoes_regiao)
        regiao = input("Região [opções: região_a, região_b, região_c, região_d]: ").strip().lower()
    

    opcoes_tipo_de_solo = ["arenoso", "argiloso", "franco"]
    tipo_de_solo = input("Tipo de solo [opções: arenoso, argiloso, franco]: ").strip().lower()

    while tipo_de_solo not in opcoes_tipo_de_solo:
        print("Opção inválida. Escolha entre:", opcoes_tipo_de_solo)
        tipo_de_solo = input("Tipo de solo [opções: arenoso, argiloso, franco]: ").strip().lower()
    

    opcoes_irrigacao = ["aspersão", "gotejamento", "inundação", "nenhuma"]
    irrigacao = input("Irrigação [opções: aspersão, gotejamento, inundação, nenhuma]: ").strip().lower()

    while irrigacao not in opcoes_irrigacao:
        print("Opção inválida. Escolha entre:", opcoes_irrigacao)
        irrigacao = input("Irrigação [opções: aspersão, gotejamento, inundação, nenhuma]: ").strip().lower()
    

    opcoes_cultura_anterior = ["arroz", "cevada", "milho", "nenhuma", "trigo"]
    cultura_anterior = input("Cultura anterior [opções: arroz, cevada, milho, nenhuma, trigo]: ").strip().lower()

    while cultura_anterior not in opcoes_cultura_anterior:
        print("Opção inválida. Escolha entre:", opcoes_cultura_anterior)
        cultura_anterior = input("Cultura anterior [opções: arroz, cevada, milho, nenhuma, trigo]: ").strip().lower()
    

    novo_dado = pd.DataFrame([{
        "umidade_solo_%": umidade_solo,
        "ph_solo": ph_solo,
        "precipitação_mm": precipitacao_mm,
        "temperatura_c": temperatura_c,
        "fertilizante_usado_kg": fertilizante_usado_kg,
        "pesticidas_usados_kg": pesticidas_usados_kg,
        "densidade_de_plantio(plantas/m²)": densidade_de_plantio,
        "cultura": cultura,
        "região": regiao,
        "tipo_de_solo": tipo_de_solo,
        "irrigação": irrigacao,
        "cultura_anterior": cultura_anterior
    }])

    return novo_dado


novo_dado = coletar_dados_usuario()

onehot_encoded_novo = onehot_encoder.transform(novo_dado[colunas_categoricas])
encoded_columns = onehot_encoder.get_feature_names_out(colunas_categoricas)
onehot_df_novo = pd.DataFrame(onehot_encoded_novo, columns=encoded_columns, index=novo_dado.index)

novo_dado_processado = pd.concat([novo_dado.drop(columns=colunas_categoricas),onehot_df_novo],axis=1)

# Escala apenas as colunas numéricas usando o scaler já treinado no dataset original
X_scaled_novo = scaler_standard.transform(novo_dado_processado[colunas_numericas])
df_scaled_novo = pd.DataFrame(X_scaled_novo,columns=colunas_numericas,index=novo_dado_processado.index)

# Junta os dados numéricos escalados com as colunas categóricas one-hot
novo_dado_processado_final = pd.concat([df_scaled_novo,novo_dado_processado.drop(columns=colunas_numericas)],axis=1)

# Garante que as colunas estejam na mesma ordem usada no treinamento
novo_dado_processado_final = novo_dado_processado_final.reindex(columns=X_prod.columns,fill_value=0)
previsao_produtividade = modelo_lr_prod.predict(novo_dado_processado_final)[0]


conexao = sqlite3.connect("banco.db")

df_previsao = pd.DataFrame([{"produtividade_prevista_ton_por_ha": previsao_produtividade}])

df_previsao.to_sql(
    "previsões",
    conexao,
    if_exists="append",
    index=False
)

conexao.close()

print("PREVISÃO SALVA NO BANCO DE DADOS....")
print()
print()

print(f"Produtividade prevista ton/ha: {previsao_produtividade:.2f}")
print()
print()
print()

