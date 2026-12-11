# Modelo de Inadimplência: LightGBM calibrado + política de crédito

Case DS Accelerator (WeCogno). O modelo estima, no momento do pedido, a **probabilidade de inadimplência (PD)** de um contrato de crédito pessoa física. A política transforma essa PD em uma de três decisões: **aprovar**, **aprovar com ajuste** ou **recusar**. As decisões para os 50.000 pedidos da `base_submissao` estão em [`reports/previsoes_submissao.csv`](reports/previsoes_submissao.csv).

| Documento | Para quem |
|---|---|
| [`reports/RELATORIO.md`](reports/RELATORIO.md) | Banca: o projeto completo, a política explicada passo a passo e um apêndice com cada métrica |
| [`reports/00_plano_techlead.md`](reports/00_plano_techlead.md) | O plano fixado antes da modelagem (alvo, validação, metas) |
| `notebooks/01–05` | O porquê de cada etapa, com tabelas e gráficos |
| `dicionario_dados.xlsx`, `README - Modelo de inadimplência.pdf` | Dicionário das bases e enunciado do case |

---

## Como o modelo funciona, de ponta a ponta

```
dados/ (4 bases brutas)
  │  clean.py     corrige duplicados, grafias, datas, rendas e escalas
  ▼
data/interim/
  │  target.py    define quem é "mau" (60+ dias de atraso no 1º ano)
  │  features.py  monta 45 variáveis com o que o banco sabia NA DATA do pedido
  │  split.py     separa treino / validação / teste pelo tempo
  ▼
data/processed/
  │  train.py     escolhe hiperparâmetros (Optuna) e treina o LightGBM final
  │  evaluation.py calibra a PD e mede o modelo no teste
  ▼
models/ + reports/04_avaliacao.json
  │  politica.py  PD → score → faixa → decisão + motivos
  ▼
reports/previsoes_submissao.csv
```

### 1. Dados e tratamento (`src/clean.py`)
São quatro bases: cadastro (50.600 linhas), pedidos a escorar (50.400), histórico de pedidos desde 2017 (211.944) e histórico de parcelas (1,66 mi). A sujeira proposital foi corrigida antes de qualquer transformação, e cada correção foi contada em [`reports/01_qualidade_dados.json`](reports/01_qualidade_dados.json):
- **Clientes duplicados:** fica o primeiro registro.
- **Grafias diferentes** (`MASCULINO`, `nao`, `segunda feira`): unificadas na forma mais frequente.
- **"Não informado":** vira nulo.
- **Renda em texto:** convertida para número.
- **Datas e horas impossíveis:** viram nulo.
- **Crédito 100x maior que o bem:** dividido por 100.
- **Decisão posterior ao 1º vencimento:** data reconstruída.
- **Parcelas duplicadas:** removidas.

### 2. O que é inadimplir (`src/target.py`)
**Mau = atraso de 60 dias ou mais em alguma parcela que vence nos 12 primeiros meses do contrato.** Entram só contratos aprovados e maduros, ou seja, cuja janela de 12 meses + 60 dias terminou antes do fim dos dados (22/02/2025). Ao todo, são **96.114 contratos, com 8,7% de maus**.
- 30 dias seria atraso operacional: 42% dos clientes se recuperam antes de 60.
- 90 dias teria metade dos eventos.

### 3. O que o modelo vê (`src/features.py`)
As variáveis são ***point-in-time***: cada uma usa só o que o banco sabia **no instante do pedido**, e um teste automatizado garante isso. Treino e submissão passam pela mesma função. São 45 variáveis:

| Bloco | Exemplos |
|---|---|
| Contrato | tipo, parcela, prazo implícito (crédito ÷ parcela), crédito ÷ bem, dia e hora do pedido |
| Cadastro | idade na data do pedido, renda, renda per capita, parcela ÷ renda, crédito ÷ renda, ocupação, escolaridade, moradia, nota da região |
| Histórico de pedidos | pedidos, aprovados, recusados e cancelados anteriores, recusas por histórico de crédito, pedidos nos últimos 12 meses, tempo de relacionamento |
| Comportamento de pagamento | atraso médio e máximo, % de parcelas atrasadas (total e 12 meses), parcelas vencidas em aberto, dias de antecipação, % do valor pago |

**Ficam de fora:**
- `sexo`, por não discriminação (é usada só para auditar a equidade);
- `valor_bem` e `valor_credito`, que sozinhas não têm poder preditivo (AUC 0,52), não mudam a AUC do modelo e são as que mais diferem entre o histórico e a submissão.

### 4. Treino e validação (`src/split.py`, `src/train.py`)
Os contratos são separados **pelo tempo**, porque o modelo vai escorar pedidos futuros:

| Conjunto | Período | Contratos | Maus | Uso |
|---|---|---|---|---|
| Treino | fev/2017 – out/2022 | 67.318 | 8,9% | Escolha de hiperparâmetros (CV de 5 folds) |
| Validação | out/2022 – mai/2023 | 14.459 | 7,6% | Decisões de modelagem, calibração e cutoff |
| Teste | mai/2023 – dez/2023 | 14.337 | 8,8% | Medição final, sem ajuste depois |

- **Validação cruzada:** 5 folds **agrupados por cliente** (um cliente nunca aparece em dois folds) e estratificados pelo alvo.
- **Optuna:** 40 tentativas buscando a maior AUC média da CV, com *early stopping* de 100 árvores. Melhor resultado: AUC 0,682 com 109 árvores; `learning_rate` 0,025, `num_leaves` 53, `min_child_samples` 315, `feature_fraction` 0,32, `bagging_fraction` 0,87, `lambda_l1` 0,010, `lambda_l2` 0,009.
- **Modelo final:** retreinado com **treino + validação**. Na validação, tirar do treino os 20% de contratos mais recentes custa 0,009 de AUC; dado recente é o que mais ajuda a prever o período seguinte.
- **Calibração (`src/evaluation.py`):** Platt, PD = 1 / (1 + e^−(1,16 · log-odds + 0,40)). Os coeficientes vêm das previsões fora da amostra (5 folds agrupados por cliente) da validação. A calibração não muda a ordem dos clientes, só a escala da PD.

### 5. Resultados (teste out-of-time)

| Métrica | Validação (fora da amostra) | **Teste** | Meta |
|---|---|---|---|
| AUC | 0,706 | **0,686** | — |
| Gini | 0,411 | **0,371** | ≥ 0,40 |
| KS | 0,310 | **0,276** | ≥ 0,30 |
| PR-AUC (aleatório ≈ taxa de maus) | 0,165 (0,076) | **0,173** (0,088) | — |
| Brier | 0,067 | **0,077** | — |

- **Metas:** atingidas na validação, mas não no teste. Variáveis novas, outros recortes de tempo e mais árvores não acrescentaram sinal (relatório, seção 6.5). O próximo ganho depende de informação nova, como dados de bureau.
- **O que mais pesa (SHAP):** antecipação de pagamento, % de parcelas atrasadas, prazo implícito, contratos aprovados anteriores e crédito médio já concedido.
- **Valor do histórico:** o histórico de pedidos e pagamentos agrega +0,035 de AUC (CV de 0,647 sem ele para 0,682 com ele).
- **Calibração:** a PD média no teste é 7,4%, contra 8,8% observado. O teste teve mais inadimplência que a validação, e por isso a produção prevê recalibração periódica.
- **Equidade:** AUC de 0,678 para mulheres e 0,704 para homens, sem PD inflada para nenhum dos grupos.

### 6. A política (`src/scorecard.py`, `src/politica.py`)
1. **Lucro esperado:** se o cliente paga, o banco ganha 10% do valor; se não paga, perde 45% (LGD). Aprovar compensa enquanto a PD fica abaixo de 10 ÷ (10 + 45) = **18,2%**.
2. **Cutoff:** testando todos os cortes na validação, o maior lucro ficou em **PD 19,5%**, que corresponde ao **score 456**.
3. **Score:** 600 + 57,7 · ln(odds bom:mau ÷ 50), numa escala de 0 a 1000 em que maior = melhor. Cada 40 pontos dobram as chances de bom pagamento.
4. **Faixas:**

| Faixa | PD | % do teste | Inadimplência observada | Decisão |
|---|---|---|---|---|
| A | < 3% | 15,3% | 2,3% | Aprovar |
| B | 3–6% | 38,8% | 5,9% | Aprovar |
| C | 6–10% | 22,8% | 10,2% | Aprovar |
| D | 10–19,5% | 18,4% | 14,0% | Aprovar com ajuste (juros extras ≈ 6,6%, valor menor ou entrada) |
| E | > 19,5% | 4,8% | 25,9% | Recusar |

5. **Spread mínimo de risco** = PD × 45% ÷ (1 − PD): é a taxa extra que faz os bons pagadores cobrirem a perda dos maus. Ele é calculado para cada cliente.

**No teste:** aprovação de 95,2%, inadimplência da carteira aprovada de **7,9% (contra 8,8%)** e lucro **+2,7%** sobre aprovar todos. Se o banco priorizar reduzir a inadimplência, o **corte de 15%** quase não muda o lucro (+2,6%) e leva a inadimplência a 7,6% (relatório, seção 7.8).

**Na submissão:** 76,9% aprovar, 16,2% aprovar com ajuste e 6,9% recusar.

### 7. Saídas

| Arquivo | Conteúdo |
|---|---|
| `reports/previsoes_submissao.csv` | Uma linha por cliente: `id_cliente`, `pd`, `score`, `faixa`, `decisao`, `spread_risco_min` e `motivo_1..3` (as 3 variáveis que mais aumentaram o risco, via SHAP, para explicar a decisão ao cliente, conforme o art. 20 da LGPD) |
| `reports/01_qualidade_dados.json` | Contagem de cada correção do tratamento |
| `reports/03_modelagem.json`, `03_optuna_trials.csv` | Hiperparâmetros, AUC da CV, ablação, importância e as 40 tentativas |
| `reports/04_avaliacao.json` | Métricas (validação, teste, teste sem calibração, modelo só com treino), decis de PD, matriz de confusão e trade-off por corte, SHAP, PSI e equidade |
| `reports/05_politica.json`, `05_curva_lucro_validacao.csv` | Cutoff, faixas, simulação, cenários de corte e sensibilidade às premissas |
| `reports/figures/` | ROC, calibração, score, SHAP, lucro × cutoff e faixas |
| `models/` (gerado, fora do git) | `lgbm.txt` (modelo final), `lgbm_treino.txt` (só treino, para comparação), `features.json`, `calibracao.json`, previsões OOF e de validação/teste |

---

## Estrutura
```
dados/                 bases originais (versionadas, nunca alteradas)
src/
  config.py            caminhos, definição do alvo, premissas financeiras (ganho, LGD, escala do score)
  clean.py             tratamento de cada base + log de qualidade
  target.py            parcelas por vencimento, DPD e variável alvo
  features.py          features point-in-time (treino e submissão pela mesma função)
  split.py             split out-of-time 70/15/15 + 5 folds agrupados por cliente
  train.py             Optuna + LightGBM + ablação + modelo final em treino+validação
  metrics.py           AUC, Gini, KS, PR-AUC, Brier, PSI
  evaluation.py        calibração, teste, SHAP, PSI, equidade, figuras
  scorecard.py         score 0–1000, faixas, lucro, spread de risco
  politica.py          cutoff por lucro, simulação, decisões e motivos da submissão
notebooks/01–05        exploração · separação · modelagem · avaliação · política
reports/               relatório, plano, métricas (json), figuras, previsões
tests/                 tratamento, alvo, point-in-time, split, score/faixas/lucro e PSI
data/, models/         gerados pelos comandos abaixo (fora do git)
```

## Como reproduzir
Requer Python 3.12. No Windows (Git Bash ou PowerShell):
```bash
py -3.12 -m venv venv && venv/Scripts/pip install -r requirements.txt
venv/Scripts/python -m src.clean         # tratamento -> data/interim + reports/01_qualidade_dados.json
venv/Scripts/python -m src.target        # alvo -> data/interim/alvo.parquet
venv/Scripts/python -m src.features      # features -> data/processed/base_modelagem.parquet e base_submissao.parquet
venv/Scripts/python -m src.split         # split OOT -> data/processed/split_ids.parquet
venv/Scripts/python -m src.train         # Optuna (40 tentativas) + modelo final (~15 min)
venv/Scripts/python -m src.evaluation    # calibração + teste + SHAP/PSI/equidade -> reports/04_avaliacao.json
venv/Scripts/python -m src.politica      # cutoff, faixas -> reports/05_politica.json e previsoes_submissao.csv
venv/Scripts/python -m pytest            # testes
```
A execução é determinística (`SEED = 42`): os mesmos comandos geram os mesmos números.

Os notebooks leem os arquivos gerados acima. Para atualizar as saídas, rode a partir da pasta `notebooks/`:
```bash
cd notebooks && ../venv/Scripts/python -m jupyter nbconvert --to notebook --execute --inplace 0*.ipynb
```

## Limitações e próximos passos
- **Poder moderado (Gini 0,37), abaixo da meta no teste.** Não há dados de bureau, e o cadastro é uma foto atual, não a da data de cada contrato. Integrar bureau (Serasa/SPC/SCR) é o maior ganho esperado.
- **A submissão é diferente do histórico.** Os pedidos são ~4x maiores e mais longos (PSI da PD 0,107, zona de atenção) e se parecem mais com os pedidos *recusados* do histórico do que com os aprovados usados no treino. É preciso monitorar o PSI, recalibrar com as primeiras safras e aprovar um grupo de controle na faixa E para medir os recusados.
- **O alvo só enxerga parcelas registradas.** Contratos sem parcelas e pedidos recusados não têm desempenho (não há inferência de rejeitados).
- **Ganho e LGD são premissas.** A sensibilidade está em `reports/05_politica.json`, e o cutoff se ajusta sem retreinar o modelo.
- **O teste foi lido duas vezes:** uma no modelo original e outra no final, com a configuração decidida antes, na validação. A prova limpa será a safra de 2024, quando amadurecer.
