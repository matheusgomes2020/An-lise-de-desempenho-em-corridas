# Telemetria de Corrida & Modelagem de GAP Pessoal (K-Means, PCA, XGBoost e SHAP)

Pipeline de Ciência de Dados ponta a ponta aplicado a **2+ anos de telemetria real de corrida (2024–2026)**, integrando ETL de dados brutos do Huawei Health, análise exploratória longitudinal e tática, descoberta não supervisionada de perfis fisiológicos e modelagem preditiva explicável para inferir uma **curva empírica pessoal de GAP (*Grade Adjusted Pace*)** sem vazamento de dados.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-K--Means%20%7C%20PCA-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-189AB4?style=flat)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-FF0051?style=flat)

---

## Contexto e Problema

Plataformas esportivas como o Strava utilizam curvas genéricas de *Grade Adjusted Pace* (GAP) baseadas em médias populacionais para estimar o esforço equivalente no plano. Na prática, o custo real de uma subida varia conforme a biomecânica individual, a inércia dos metros anteriores, a fadiga acumulada e variações de massa corporal ao longo do tempo.

Este projeto transforma exportações brutas de sensores vestíveis (GPS, barômetro, frequência cardíaca e cadência) em respostas quantitativas para duas perguntas centrais:
1. **Estrutura dos treinos (Não Supervisionado):** Quais perfis fisiológicos reais existem no histórico e como o padrão de treinamento evoluiu entre 2024 e 2026?
2. **Física do ritmo (Supervisionado + XAI):** Quantos segundos por quilômetro cada `+1%` de subida custa, quanto cada `-1%` de descida devolve e como terreno, fadiga, BPM e peso corporal interagem em trechos de 100 metros?

---

## Principais Resultados

* **Descoberta de 5 perfis fisiológicos (`K-Means K=5` + `PCA`):** A redução dimensional sobre 185 corridas (≥ 3 km) preservou **89,3% da variância em 3 eixos ortogonais** — **Intensidade/Velocidade (`PC1`: 48,8%)**, **Volume (`PC2`: 22,1%)** e **Deriva Cardíaca (`PC3`: 18,5%)** (com **70,8%** preservados na projeção 2D).
* **Modelagem sem *Data Leakage* (`XGBoost` + `GroupKFold`):** Em **10.697 trechos limpos de 100 m** (193 sessões), o XGBoost regularizado superou a regressão linear (`Ridge`) em todas as métricas fora da amostra, atingindo **MAE de 23,45 s/km no CV** (`R² = 0,263`) e **21,94 s/km no Teste Holdout** (`R² = 0,368`), com redução de **33% no gap de overfitting** entre treino e validação.
* **Curva Empírica de GAP Pessoal (assimetria de `1,73x`):** Em rampas contínuas (`0%` a `±6%`), cada **`+1%` de subida custa `+4,9 s/km`** (com quebra acentuada a partir de `+6%`: `+29,1 s/km`), enquanto cada **`-1%` de descida devolve `-2,8 s/km`** — revelando um **teto de frenagem excêntrica a partir de `-4%` (`-16,5 s/km`)**.
* **Explicabilidade (`SHAP`):** Além da inclinação instantânea (`8,93 s/km` de impacto médio absoluto), a **inclinação dos 100 m anteriores (`lag1`: `6,20 s/km`)** emergiu como o 2º maior driver do ritmo, quantificando a "memória mecânica" do relevo. Em subidas íngremes (`+7,5%`), o modelo também isolou a penalidade gravitacional do peso corporal (até **`+10,0 s/km`** extras na fase de `88,5 kg`).

---

## Arquitetura do Pipeline

| Etapa | Arquivo | Escopo Técnico |
| :--- | :--- | :--- |
| **00. Ingestão & ETL** | `etl_telemetria_huawei.py` | Extração das exportações do Huawei Health, integração do histórico de peso corporal e geração das bases consolidadas (por sessão e trechos de 100 m). |
| **01. EDA Macro** | `01_eda_macro_evolucao.ipynb` | Evolução longitudinal das corridas (≥ 3 km) entre 2024 e 2026: volume mensal, ritmo, eficiência aeróbica e composição corporal. |
| **02. EDA Tática & Relevo** | `02_eda_tatica_e_relevo.ipynb` | Comportamento intrasséries (splits, estratégia por km, atraso cardíaco em 100 m) e diagnóstico exploratório do impacto de inclinação e peso. |
| **03. Perfis de Treino** | `03_clusterizacao_kmeans.ipynb` | Padronização (`StandardScaler`), seleção de `K=5` (Cotovelo + Silhouette), projeção `PCA` (3 componentes / 89,3% da variância) e migração anual de perfis. |
| **04. GAP & Explicabilidade** | `04_modelagem_gap_xgboost_shap.ipynb` | Funil de saneamento físico, recálculo do alvo ancorado no plano, `GroupShuffleSplit`/`GroupKFold`, tuning do `XGBoost` e explicabilidade global/local via `SHAP`. |

---

## Etapa 03 — Perfis Fisiológicos (K-Means + PCA)

As 185 sessões consolidadas (≥ 3 km) foram padronizadas em 5 variáveis (`distancia_km`, `pace_dec`, `bpm_medio`, `pct_tempo_bpm_165+` e `deriva_cardiaca`) e segmentadas em 5 perfis ordenados por exigência fisiológica: *Base Leve / Regenerativo*, *Esforço Alto (Baixa Eficiência)*, *Cruzeiro Aeróbico*, *Longão Ritmado* e *Limiar Curto / 5K Forte*.

| Variável Original | PC1 (48,8% — Intensidade) | PC2 (22,1% — Volume) | PC3 (18,5% — Fadiga/Deriva) |
| :--- | :---: | :---: | :---: |
| `distancia_km` | `0.190` | **`0.821`** | `-0.277` |
| `pace_dec` | **`-0.491`** | `-0.280` | `0.176` |
| `bpm_medio` | **`0.575`** | `-0.310` | `-0.102` |
| `pct_tempo_bpm_165+` | **`0.590`** | `-0.289` | `-0.001` |
| `deriva_cardiaca` | `0.211` | `0.260` | **`0.939`** |

![Mapa 2D dos Perfis de Treino e Evolução Anual](images/09_clusters_kmeans_pca_evolucao.png)

---

## Etapa 04 — Modelagem Preditiva de GAP (XGBoost + SHAP)

### 1. Saneamento Físico e Prevenção de *Data Leakage*
A base granular bruta (`12.121` trechos / `227` sessões) passou por um funil documentado para remover artefatos de sensor sem distorcer o fenômeno físico:
* **Filtros físicos:** sessões ≥ 3 km, trechos completos (`95–105 m`), exclusão da arrancada (`trecho_100m >= 2`), inclinação plausível (`[-12%, +12%]` contra picos de barômetro de `±40%`), corrida contínua (`cadencia_media >= 140`, `pace` entre `3:30` e `9:30/km`) e corte de falhas ópticas de pulso (`bpm_medio >= 110`), resultando em **10.697 trechos válidos (193 corridas)**.
* **Recálculo do alvo (`delta_pace_plano`):** o delta pré-calculado no arquivo bruto continha distorções de até `-617 s/km` causadas por pausas na média original. O alvo foi recalculado sobre a base limpa e ancorado na **mediana dos trechos planos (`-1,5%` a `+1,5%`)** de cada corrida.
* **Auditoria anti-vazamento:** variáveis consequência do ritmo (`cadencia_*`, `tempo_seg`, `delta_bpm`) foram removidas de `X`. A divisão treino/teste foi feita exclusivamente por **corrida inteira** via `GroupShuffleSplit` (`154` corridas no treino / `39` corridas inéditas no teste; **0 sessões em comum**) e otimização via `GridSearchCV` com `GroupKFold (5x)`.

### 2. Benchmark de Modelos e Regularização

| Modelo | Treino MAE (s/km) | CV MAE (s/km) | Teste MAE (s/km) | Treino R² | CV R² | Teste R² | Gap R² (Tr–CV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Dummy Mediana) | — | 28,39 | 28,44 | — | -0,002 | 0,000 | — |
| Linear (Ridge) | — | 25,20 | 24,17 | — | 0,179 | 0,245 | — |
| XGBoost (Inicial) | 19,84 | 23,52 | 21,94 | 0,481 | 0,258 | 0,373 | 0,223 |
| **XGBoost (Regularizado)** | **20,99** | **23,45** | **21,94** | **0,411** | **0,263** | **0,368** | **0,149** |

> *Nota metodológica:* Como variáveis de sessão (`peso_kg`, `dist_total_m`) são constantes dentro de uma mesma corrida, árvores profundas tendem a memorizar sessões individuais. A regularização (`max_depth=4`, `n_estimators=250`, `min_child_weight=20`, `reg_lambda=5.0`) reduziu o *overfitting* em **33%** mantendo o melhor desempenho em validação cruzada.

### 3. Explicabilidade Global e Curva Empírica de GAP

![SHAP Global Beeswarm](images/11_shap_global_beeswarm.png)

![Curva Empírica de GAP Pessoal e Dependências SHAP](images/12_curva_gap_pessoal_shap.png)

### 4. Decomposição Local (`SHAP Waterfall`) e Limites Causais

A análise local permite auditar previsões trecho a trecho em cenários extremos do conjunto de teste:
* **Subida íngreme (`+7,5%` | `88,5 kg` | Real: `+69,0 s/km` vs. Previsto: `+51,0 s/km`):** soma de `+26,32 s/km` da inclinação atual, `+10,00 s/km` da interação com peso corporal elevado e `+9,43 s/km` da inércia dos 100 m anteriores.
* **Chegada em descida de 10 km (`-5,2%` | `181 bpm` | Real: `-106,2 s/km` vs. Previsto: `-64,0 s/km`):** combinação de `-27,70 s/km` de 300 m contínuos em declive, `-11,05 s/km` de esforço cardíaco máximo e `-14,51 s/km` de aceleração final (*kick*).
* **Distinção entre contribuição preditiva e causalidade:** no *sprint* final de 10 km, `ganho_elev_acum_m = 159,7 m` aparece com contribuição negativa (`-11,26 s/km`). Trata-se de um **proxy posicional** (valores de teto altimétrico só ocorrem nos metros finais dos percursos longos, onde há aceleração de chegada), e não de um efeito físico de que acumular subidas acelere o corredor.

![SHAP Local Subida Íngreme](images/13_shap_waterfall_subida.png)

![SHAP Local Chegada em Descida](images/14_shap_waterfall_descida.png)

---

## Estrutura do Repositório

```text
├── data/
│   ├── raw/                               # Exportações brutas de telemetria
│   └── processed/                         # Bases consolidadas por sessão e trechos de 100 m
├── images/                                # Gráficos exportados em alta resolução (150 dpi)
├── etl_telemetria_huawei.py               # Script de ETL e consolidação de peso/telemetria
├── 01_eda_macro_evolucao.ipynb            # Análise exploratória macro (evolução 2024–2026)
├── 02_eda_tatica_e_relevo.ipynb           # Análise tática de splits e impacto do relevo
├── 03_clusterizacao_kmeans.ipynb          # Perfis fisiológicos (K-Means K=5 + PCA)
├── 04_modelagem_gap_xgboost_shap.ipynb    # Curva empírica de GAP (XGBoost + SHAP)
├── requirements.txt
└── README.md
```

---

## Stack Tecnológica

* **Linguagem & Manipulação:** Python, Pandas, NumPy
* **Machine Learning & Explicabilidade:** Scikit-Learn (`StandardScaler`, `KMeans`, `PCA`, `Ridge`, `GroupShuffleSplit`, `GroupKFold`, `GridSearchCV`), XGBoost, SHAP
* **Visualização:** Matplotlib, Seaborn

---

## Como Executar

```bash
git clone [https://github.com/matheusgomes2020/](https://github.com/matheusgomes2020/)<nome-do-repositorio>.git
cd <nome-do-repositorio>
pip install -r requirements.txt
python etl_telemetria_huawei.py
```

Em seguida, execute os notebooks na ordem sequencial (`01` a `04`) para reproduzir as análises exploratórias, a segmentação de perfis e a modelagem de GAP.
