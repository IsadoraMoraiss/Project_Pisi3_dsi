# 🗺️ Brasil em Foco - Análise e Predição de Potencial Turístico
>Projeto da Disciplina de PISI 3 - UFRPE
>
>Análise Exploratória de Dados (EDA) + Machine Learning (ML) + Dashboard Interativo (Dash)
---
## 🎯 Sobre o Projeto
O projeto **Brasil em Foco** tem como propósito central investigar e visualizar indicadores socioeconômicos do território brasileiro, abrangendo múltiplas dimensões — desenvolvimento humano, mobilidade urbana, tecnologia, agronegócio e turismo. 

A narrativa principal é analisar desigualdades de aproveitamento turístico entre municípios brasileiros semelhantes, separando territórios consolidados daqueles com bons fundamentos e estrutura ainda pouco convertida. O projeto está dividido em três vertentes principais:

### 📊 EDA (Exploratory Data Analysis)
Análise exploratória dos dados para entender padrões, tendências e características socioeconômicas dos municípios. Inclui:
*   **Visão Geral:** diagnóstico de potencial, infraestrutura e oferta hoteleira.
*   **Análise Univariada:** posicionamento dos municípios nas distribuições nacionais e regionais.
*   **Análise Bivariada:** investigação de fatores que caminham juntos na formação de estrutura e aproveitamento turístico.
*   **Análise de Outliers:** explicação de quais municípios fogem do padrão e por que essas exceções importam.

### 🤖 ML (Machine Learning)
Desenvolvimento de modelos preditivos e de agrupamento para gerar inteligência de negócios turísticos:
*   **Clusterização:** segmentação inteligente de municípios usando algoritmos não supervisionados para identificar padrões territoriais.
*   **Regressão e Predição:** treinamento de modelos para estimar o potencial turístico dos municípios com base em indicadores de base.
*   **Explicabilidade (SHAP):** interpretação local de como cada variável impacta a predição de um município específico.

### 📈 DASH (Dashboard Interativo)
Dashboard web dinâmico e responsivo para navegação acessível por toda a análise e experimentação em tempo real:
*   Navegação multipágina com menu lateral fluído.
*   Visualizações interativas utilizando Plotly.
*   Simulador de predições permitindo ao usuário alterar variáveis e ver o impacto no potencial turístico instantaneamente.

---
## 📁 Estrutura do Projeto

```text
📦 Project_Pisi3
├── 📄 .gitignore
├── 📄 README.md
├── 📄 data
├── 📁 Análise Exploratória de Dados
│   ├── 📄 EDA_PISI_3.ipynb
│   ├── 📄 readme.md
│   └── 📁 Dashboard EDA
│       ├── 📄 BRAZIL_CITIES.csv
│       ├── 📄 NOVOS_INDICADORES.md
│       ├── 📄 app.py
│       ├── 📄 data_loader.py
│       ├── 📄 layout.json
│       ├── 📄 melhor_regressor_turismo.pkl
│       ├── 📄 ml_data.py
│       ├── 📄 requirements.txt
│       ├── 📄 retrainer.py
│       ├── 📄 run.sh
│       ├── 📁 assets
│       │   ├── 📄 README.md
│       │   ├── 📄 logo.png
│       │   └── 📄 style.css
│       ├── 📁 Components
│       │   ├── 📄 README.md
│       │   ├── 📄 __init__.py
│       │   ├── 📄 chart_card.py
│       │   ├── 📄 metric_tile.py
│       │   └── 📄 sidebar.py
│       └── 📁 Pages
│           ├── 📄 README.md
│           ├── 📄 __init__.py
│           ├── 📄 bivariada.py
│           ├── 📄 clusterizacao.py
│           ├── 📄 info_geral.py
│           ├── 📄 outliers.py
│           ├── 📄 predicao.py
│           ├── 📄 storytelling.py
│           ├── 📄 univariada.py
│           └── 📄 visao_geral.py
└── 📁 Machine Learning
    ├── 📄 CLUSTERIZAÇÂO_PISI3.ipynb
    ├── 📄 REGRESSÃO.ipynb
    └── 📄 readme.md
```
---

## 🛠️ Tecnologias Utilizadas

**Linguagem**
*   Python 3

**Data Science & Machine Learning**
*   `pandas` - Manipulação e análise de dados
*   `numpy` - Operações numéricas
*   `scikit-learn` - Algoritmos de Machine Learning (Regressão, Clusterização)
*   `shap` - Explicabilidade de Machine Learning
*   `joblib` - Serialização dos modelos treinados

**Visualização e Dashboard**
*   `dash` - Framework principal para criação da aplicação web
*   `dash-bootstrap-components` - Biblioteca de componentes Bootstrap estilizados
*   `plotly` - Criação de gráficos interativos

**Deploy**
*   `gunicorn` - Servidor WSGI para produção na nuvem (Render)

---

## 🚀 Como Começar

### Pré-requisitos
Antes de começar, você precisa ter instalado em sua máquina:
*   **Python 3.9** ou superior (Baixe em: https://www.python.org/downloads/)
*   **Git** (Baixe em: https://git-scm.com/downloads)

### Instalação

1️⃣ **Clone o repositório**
Abra o terminal e execute:
```bash
git clone https://github.com/IsadoraMoraiss/Project_Pisi3.git
cd Project_Pisi3/Análise Exploratória de Dados/Dashboard EDA
```
*(Nota: O caminho acima reflete a estrutura hospedada no GitHub)*

2️⃣ **Crie um ambiente virtual** (Recomendado)
* No Windows:
```bash
python -m venv .venv
.venv\Scripts\activate
```
* No Mac/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

3️⃣ **Instale as dependências**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Como Executar

### Dashboard Interativo (DASH)

Para rodar a aplicação web localmente e ver a análise completa:

```bash
python app.py
```
Aguarde a mensagem no terminal e acesse no seu navegador: `http://127.0.0.1:8050/`

**O que você poderá fazer:**
* Navegar entre as abas de análise exploratória.
* Visualizar mapas e gráficos interativos gerados sob demanda.
* Acessar a aba **Predição & Insights (ML)** para prever o potencial turístico simulando novos cenários para municípios, visualizando a explicação local das variáveis influentes (SHAP).

### Machine Learning (ML)

Para explorar como o modelo foi construído, avaliar métricas ou treinar novos dados:

**Opção 1: Notebook Jupyter (Experimentação)**
Abra o arquivo `REGRESSÃO.ipynb` usando o Jupyter Notebook ou VS Code. Lá você encontrará todo o fluxo lógico do treinamento, divisão de features, métricas avaliadas (R², RMSE, MAE) e escolha do melhor regressor.

**Opção 2: Pipeline via Script**
Execute o script `retrainer.py` para processar os dados atuais do `BRAZIL_CITIES.csv` e exportar um novo modelo `.pkl` atualizado:
```bash
python retrainer.py
```

---

## 📊 Dataset

**Brasil em Foco - Indicadores Socioeconômicos Brasileiros**
O dataset baseia-se em indicadores compilados de todos os mais de 5.500 municípios do Brasil, cobrindo áreas vitais para diagnóstico territorial.

**Principais dimensões:**
*   **População & Área:** Tamanho, densidade demográfica, etc.
*   **Economia:** PIB per capita, arrecadação, IDHM.
*   **Mobilidade & Frota:** Veículos, infraestrutura urbana.
*   **Turismo:** Hospedagens, infraestrutura hoteleira, classificação turística.
*   **Agronegócio & Tecnologia:** Estabelecimentos agropecuários, conectividade.

O arquivo principal em uso é o `BRAZIL_CITIES.csv` (localizado na raiz do repositório da aplicação).

---

## 👥 Contribuidores

Projeto desenvolvido para a disciplina de **PISI 3** (Projeto Interdisciplinar para Sistemas de Informação III).
*   **Professor:** Gabriel Alves
*   **Instituição:** Universidade Federal Rural de Pernambuco (UFRPE) - Curso de Sistemas de Informação
*   **Equipe (Membros):** Arthur Barbosa, Danielly Nunes, Gabriel Sabino, Isadora Morais e Luiz Vinicius
