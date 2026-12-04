# Modelo de inadimplência e política de crédito

Case WeCogno / DS Accelerator (enunciado em `README - Modelo de inadimplência.pdf`): estimar a probabilidade de inadimplência de cada contrato de crédito para pessoa física, definir uma política de crédito (aprovar, aprovar com ajuste, rejeitar) e pontuar a base de submissão.

## Entregas
| Entrega | Onde |
|---|---|
| Modelo de P(inadimplência) | LightGBM com calibração de Platt (`notebooks/03`, `notebooks/04`) |
| Política de crédito | p₁ = 0,057 e p₂ = 0,148 + regra de atraso (`notebooks/04`, `src/policy.py`) |
| Modelo final | `models/modelo_final.joblib` (modelo, calibrador, cortes p₁/p₂, variáveis e categorias) |
| Previsões da submissão | `submissao/previsoes.csv` (`id_cliente`, `probabilidade`, `decisao`, `decisao_modelo`, `faixa_gestao`; 1 linha por cliente) |
| Decisões e alternativas | `docs/DECISOES.md` (o `docs/PLANO.md` é o plano original; onde divergem, vale o `DECISOES.md`) |
| Medidas estatísticas explicadas | `docs/METRICAS.md` |
| Modelo em uso (API, app, Docker) | `api/`, `app/`, `src/scoring.py`; explicação leiga em `docs/PASSO_A_PASSO.md` |

## Problema e dados
- Bases em `dados/`: cadastro (1 linha por cliente), histórico de empréstimos (1 por contrato), histórico de parcelas (1 por pagamento) e a base de submissão (contrato mais recente de cada cliente, sem target).
- **Target:** o contrato é inadimplente se alguma das **6 primeiras parcelas** (ou todas, se o prazo for menor) passar de **30 dias** de atraso, medido só até a data de performance (vencimento da última parcela da janela + 31 dias). Parcela "pulada" (não paga, com uma posterior paga) recebe o atraso da seguinte. 115.062 contratos, 7,6% inadimplentes. É atraso precoce, não o default de Basileia (90+).
- **Variáveis:** o que se conhece na solicitação: contrato sem valores, cadastro e o **histórico** do cliente até aquela data: atrasos, pontualidade, parcelas em aberto sobre a renda e contratos e recusas anteriores (conjunto I, 26 variáveis). Os valores do contrato mudaram de escala na submissão e ficaram de fora.
- **Separação fora do tempo:** treino até 2022 (71.781), validação 2023 (27.685) e teste 2024 (15.596).

### Como o histórico ajuda a prever
1. No treino, cada contrato antigo vira uma linha: cadastro + histórico **até a decisão** → desfecho nas 6 parcelas seguintes.
2. Na submissão, o mesmo cálculo vai até a data do pedido (92,5% dos clientes têm histórico).
3. O que acontece depois da data de performance não entra no target daquele contrato; vira histórico do próximo pedido.

## Resultados
**As métricas abaixo são as da etapa de seleção** (modelo treinado até 2022). O modelo em uso foi retreinado até 2023 e calibrado em 2024, **sem teste independente**.

| | Validação (2023) | Teste (2024) |
|---|---|---|
| ROC-AUC (LightGBM, conjunto I), IC 95% por cliente | 0,742 (0,730–0,752) | 0,747 (0,733–0,762) |
| ROC-AUC só com o histórico de atrasos (conjunto H) | 0,717 | 0,707 |
| ROC-AUC sem o histórico | 0,664 | 0,625 |
| F1 / recall no limiar de máximo F1 | 0,292 / 0,340 | 0,293 / 0,299 |
| Baseline logístico, conjunto H (AUC) | 0,668 | 0,668 |

- **LightGBM** é o modelo padrão; o XGBoost (referência, no conjunto H) fica 0,012 a 0,016 de AUC abaixo.
- **Calibração:** Platt. No teste o modelo de seleção subestima o risco: 6,1% previsto contra 7,8% observado.
- **Política:** `p < p₁` aprova direto; `p₁ ≤ p < p₂` aprova com ajuste; `p ≥ p₂` rejeita. Na seleção (validação): 50% aprovados direto (inadimplência 2,6%), 42% com ajuste (7,1%) e 9% rejeitados (25,5%); recall de "não aprovar direto" 80,0% (79,2% no teste). A perda esperada cai 28% (validação) e 31% (teste), só pela rejeição.
- **Regra de atraso** (fora do modelo): parcela em aberto há 31–90 dias não é aprovada direto; há mais de 90, rejeita. Muda 289 decisões da submissão.
- **Submissão (modelo em uso):** 56,9% aprovar, 24,8% ajuste e 18,3% rejeitar. `faixa_gestao` (A–E) é só visão de acompanhamento.

## Limitações
- Poder preditivo moderado (AUC 0,75).
- **O modelo em uso não tem avaliação fora da amostra** até chegar safra nova.
- **O teste não confirma a política:** quase todas as métricas ficam fora do IC 95% da validação, porque a taxa de inadimplência subiu.
- **Clientes já vistos no treino:** 69% da submissão. AUC no teste: 0,750 (já vistos) e 0,644 (novos). As variáveis de histórico não melhoram a avaliação de cliente novo, que quase não é aprovado direto na validação (7%).
- **Viés de seleção:** só aprovados têm desfecho; o desempenho nos recusados é desconhecido. O histórico começa em 2017 e `sem_historico` é muito mais comum no treino que na submissão (a janela de 24 meses foi testada e reprovada).
- A parcela pulada é tratada como falha de registro (suposição), e o histórico pode usar, por poucas semanas, um pagamento posterior ao pedido.
- **Submissão mais arriscada que 2024** (probabilidade média 9,0% contra 7,8%; AUC adversarial 0,71).
- Os ajustes sugeridos (limite, prazo, entrada, garantia, taxa) são recomendações de negócio; o efeito deles não foi medido. A LGD (45%, 60%, 75%) é uma premissa.

## Monitoramento
PSI do score e de cada variável por mês (atenção > 0,10, ação > 0,25), indicador precoce por safra (nb04, seção 12) e *back-test* de 2025 quando a safra amadurecer.

## Como rodar
```
python -m venv venv
venv/Scripts/pip install -r requirements.txt          # Windows; em Linux/macOS: venv/bin/pip
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_qualidade_eda.ipynb 02_target_features.ipynb 03_modelagem_lgbm_xgb.ipynb 04_avaliacao_politica.ipynb
cd .. && python -m pytest tests
```
Execute na ordem. O nb02 grava as bases em `data/` (ignorada pelo git), o nb03 faz o tuning (≈ 40 min na primeira vez; reaproveita `data/modelos_e9/*.json` depois) e o nb04 grava `submissao/previsoes.csv` e `models/modelo_final.joblib`. Python 3.12, versões fixadas em `requirements.txt`; seed 42.

## Usar o modelo
Explicação leiga de ponta a ponta, com comandos e erros comuns: `docs/PASSO_A_PASSO.md`.

```
dados/ ──► notebooks 01–04 ──► models/modelo_final.joblib ──► src/scoring.py ──┬─► API  (api/main.py, porta 8000)
                                                                                └─► app  (app/streamlit_app.py, porta 8501)
```

**Em Python** (`src/scoring.py`, o mesmo núcleo da API e do app):
```python
import sys; sys.path.insert(0, "src")
import scoring
tabela, avisos = scoring.pontuar(novos_clientes)   # probabilidade, score_bruto, decisao, decisao_modelo, faixa_gestao, alerta_atraso_aberto
contribuicoes = scoring.explicar(novos_clientes)   # SHAP: 6 maiores, em log-odds do score bruto
```
`novos_clientes` tem as colunas de `features.FEATURES["I"]`, calculadas por `features.historico_cliente`, `features.historico_cliente_novo` e `features.base_submissao`. Categoria fora do treino vira nulo e aparece em `avisos`. O modelo é um *pickle*: carregue apenas arquivos gerados por você e use as versões de `requirements.txt` (as usadas ficam em `versoes`).

**API** (`uvicorn api.main:app --port 8000`; documentação interativa em http://localhost:8000/docs):
| Endpoint | O que faz |
|---|---|
| `GET /saude` | algoritmo, calibração, versões das bibliotecas, data do modelo, p₁, p₂, métricas da seleção |
| `POST /score?explicar=false` | lista de 1 a 1.000 clientes → `probabilidade`, `score_bruto`, `decisao`, `decisao_modelo`, `faixa_gestao`, `alerta_atraso_aberto` (+ `contribuicoes` com `explicar=true`) e `avisos`. Tipo ou nome de campo errado → 422 |

```powershell
$c = '[{"tipo_contrato":"Financiamento de consumo","idade":31,"renda_anual":90000}]'
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/score?explicar=true" -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($c))
```
Campo ausente é tratado como valor faltante.

**App** (`streamlit run app/streamlit_app.py`; http://localhost:8501), em 3 abas:
1. **Pontuar cliente:** carrega um cliente da submissão, permite editar os campos e mostra a probabilidade, a decisão, o aviso da regra de atraso e as contribuições SHAP.
2. **Simular política:** sliders de p₁ e p₂ sobre os contratos de 2024 (calibração), com aprovação, inadimplência, recall e perda esperada comparados com os cortes do modelo.
3. **Submissão e monitoramento:** decisões por base, PSI por variável e as figuras de calibração e SHAP.

**Docker** (Docker Desktop aberto): `docker compose up --build` sobe a API e o app; `docker compose down` derruba os dois.

## Estrutura
```
dados/            entrada
notebooks/        01 qualidade e EDA · 02 target e features · 03 modelagem · 04 avaliação e política
src/              config, data_loader, features, train, evaluate, policy, scoring
api/              API de score (FastAPI)
app/              app de demonstração (Streamlit)
tests/            target, features, categorias novas, estatísticas (`evaluate`), cortes da política, calibrador, previsões, modelo final e API
models/           modelo final (gerado pelo nb04)
outputs/          figuras e tabelas dos notebooks (inclui os scores da validação usados pelo app)
docs/             PLANO, DECISOES, METRICAS, PASSO_A_PASSO
submissao/        previsoes.csv
Dockerfile, docker-compose.yml   imagem única com os serviços api e app
```
