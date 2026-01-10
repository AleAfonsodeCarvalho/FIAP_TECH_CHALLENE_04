import streamlit as st
import pandas as pd
import joblib
import pickle
import streamlit as st
import pandas as pd
import joblib
import pickle
import os
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import joblib # for loading the model
import pickle # for loading the scaler
from sklearn.preprocessing import LabelEncoder



# --- Configuração Inicial e Carregamento de Recursos ---

# Adicione um bloco try-except para lidar com arquivos não encontrados
try:
    # 1. Carregar modelo e scaler
    model = joblib.load('modelo_obesidade.pkl')
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)

    # 2. Carregar o DataFrame original para acesso a colunas e mappings
    df_original = pd.read_csv('Obesity.csv')

except FileNotFoundError as e:
    st.error(f"Erro ao carregar arquivos. Verifique se 'modelo_obesidade.pkl', 'scaler.pkl' e 'Obesity.csv' estão no caminho correto. Detalhe: {e}")
    st.stop() # Interrompe a execução do app Streamlit se os arquivos faltarem

# --- Definição de Variáveis de Pré-processamento ---

# Colunas definidas conforme seu notebook original
categorical_cols = df_original.select_dtypes(include='object').columns.drop('Obesity')
num_cols_for_scaling = ['Age', 'Height', 'Weight']
# As colunas não escaladas ('FCVC', 'NCP', 'CH2O', 'FAF', 'TUE') não precisam ser tratadas
# aqui se não forem usadas no modelo final, mas são usadas na coleta de input

# Mapeamento para os Selectboxes do Streamlit
categorical_cols_mapping = {col: df_original[col].unique().tolist() for col in categorical_cols}

# Criar e ajustar Label Encoders
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    le.fit(df_original[col])
    label_encoders[col] = le

# Definição final das features que o modelo espera (na ORDEM correta)
model_features = [
    'Gender_encoded', 'family_history_encoded', 'FAVC_encoded', 'CAEC_encoded',
    'SMOKE_encoded', 'SCC_encoded', 'CALC_encoded', 'MTRANS_encoded',
    'Age_scaled', 'Height_scaled', 'Weight_scaled', 'IMC'
]

# --- Função de Pré-processamento ---

def preprocess_input(input_df, label_encoders, scaler, num_cols_for_scaling, categorical_cols, model_features):
    """Aplica todas as transformações de pré-processamento ao DataFrame de entrada."""
    input_df_processed = input_df.copy()

    # 1. Label Encoding
    for col in categorical_cols:
        # Garante que o valor de entrada é válido antes de transformar
        try:
            input_df_processed[col + '_encoded'] = label_encoders[col].transform(input_df_processed[col])
        except ValueError:
            st.error(f"Valor inválido fornecido para a coluna: {col}. Por favor, selecione uma opção válida.")
            return None

    # 2. Cálculo do IMC (usa as colunas originais Height e Weight)
    # CORREÇÃO CRÍTICA: Realizado antes de dropar Height/Weight originais
    input_df_processed['IMC'] = input_df_processed['Weight'] / (input_df_processed['Height'] ** 2)

    # 3. Scaling (somente para as colunas numéricas definidas)
    df_to_scale = input_df_processed[num_cols_for_scaling]
    scaled_data = scaler.transform(df_to_scale)

    for i, col in enumerate(num_cols_for_scaling):
        input_df_processed[col + '_scaled'] = scaled_data[:, i]

    # 4. Drop das colunas originais que não são usadas no modelo final
    # Dropando as colunas que foram escaladas (Age, Height, Weight)
    input_df_processed = input_df_processed.drop(columns=num_cols_for_scaling)

    # 5. Selecionar e reordenar features finais para o modelo
    final_input_df = input_df_processed[model_features]

    return final_input_df

# --- Streamlit App ---
st.title('Aplicação Preditiva de Obesidade')
st.markdown('Este app permite visualizar os dados e fazer previsões com base nas características do paciente.')

st.sidebar.header('Configurações')
st.sidebar.info('Use o painel principal para fazer uma previsão e visualize os gráficos abaixo.')

# --- Seção: Visualização dos dados ---
st.header('Visualização dos Dados')
grafico = st.selectbox('Escolha um gráfico:', ['Distribuição da Obesidade', 'Tempo de Tela vs Obesidade'])

if grafico == 'Distribuição da Obesidade':
    fig, ax = plt.subplots(figsize=(10,5))
    sns.countplot(x='Obesity', data=df_original, palette='viridis', ax=ax, hue='Obesity', legend=False)
    for p in ax.patches:
        ax.text(p.get_x() + p.get_width()/2, p.get_height()/2, f'{p.get_height():.0f}', ha='center', va='center', color='white')
    plt.title('Distribuição dos Níveis de Obesidade')
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig)

elif grafico == 'Tempo de Tela vs Obesidade':
    fig, ax = plt.subplots(figsize=(10,6))
    sns.boxplot(x='Obesity', y='TUE', data=df_original, palette='coolwarm', ax=ax, hue='Obesity', legend=False)
    plt.title('Tempo de Tela (TUE) por Nível de Obesidade')
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig)


# --- Seção: Faça uma Previsão ---
st.header('Faça uma Previsão')

# Input fields
col1, col2 = st.columns(2)
gender = col1.selectbox('Gênero', categorical_cols_mapping['Gender'])
age = col2.number_input('Idade (anos)', min_value=1, max_value=120, value=25)
height = col1.number_input('Altura (m)', min_value=0.5, max_value=2.5, value=1.70, step=0.01)
weight = col2.number_input('Peso (kg)', min_value=10.0, max_value=300.0, value=70.0, step=0.1)
family_history = col1.selectbox('Histórico familiar de obesidade', categorical_cols_mapping['family_history'])
favc = col2.selectbox('Consome alimentos calóricos frequentemente (FAVC)?', categorical_cols_mapping['FAVC'])
fcvc = col1.slider('Frequência de consumo de vegetais/frutas/legumes (FCVC)', 1.0, 3.0, 2.0)
ncp = col2.slider('Número de refeições principais por dia (NCP)', 1.0, 4.0, 3.0)
caec = col1.selectbox('Come entre as refeições (CAEC)?', categorical_cols_mapping['CAEC'])
smoke = col2.selectbox('Fuma (SMOKE)?', categorical_cols_mapping['SMOKE'])
ch2o = col1.slider('Consumo diário de água (CH2O)', 1.0, 3.0, 2.0)
scc = col2.selectbox('Monitora o consumo de calorias (SCC)?', categorical_cols_mapping['SCC'])
faf = col1.slider('Frequência de atividade física (FAF)', 0.0, 3.0, 1.0)
tue = col2.slider('Tempo de uso de tecnologia (TUE) (h/dia)', 0.0, 2.0, 0.5)
calc = col1.selectbox('Consumo de álcool (CALC)', categorical_cols_mapping['CALC'])
mtrans = col2.selectbox('Meio de transporte principal (MTRANS)', categorical_cols_mapping['MTRANS'])


# Criação do DataFrame de entrada
input_data = {
    'Gender': gender, 'Age': age, 'Height': height, 'Weight': weight,
    'family_history': family_history, 'FAVC': favc, 'FCVC': fcvc,
    'NCP': ncp, 'CAEC': caec, 'SMOKE': smoke, 'CH2O': ch2o,
    'SCC': scc, 'FAF': faf, 'TUE': tue, 'CALC': calc, 'MTRANS': mtrans
}
input_df = pd.DataFrame([input_data])

# Botão para fazer a previsão
if st.button('Fazer Previsão'):

    # 1. Pré-processar a entrada do usuário
    final_input_df = preprocess_input(input_df, label_encoders, scaler,
                                      num_cols_for_scaling, categorical_cols,
                                      model_features)

    # Verifica se o pré-processamento foi bem-sucedido (sem erros de LabelEncoder)
    if final_input_df is not None:

        # 2. Fazer a previsão
        pred = model.predict(final_input_df)[0]

        # 3. Exibir o resultado
        st.success(f'A previsão do modelo para o nível de obesidade é: **{pred}**')