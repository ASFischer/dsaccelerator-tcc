# Modelo de Inadimplência: LightGBM calibrado + política de crédito

Case DS Accelerator (WeCogno): o modelo estima, no momento do pedido, a **probabilidade de inadimplência (PD)** de um contrato de crédito pessoa física, e a política transforma essa PD em **aprovar / aprovar com ajuste / recusar**. As previsões finais para os 50.000 pedidos da `base_submissao` estão em [`reports/previsoes_submissao.csv`](reports/previsoes_submissao.csv).

**Relatório para a banca:** [`reports/RELATORIO.md`](reports/RELATORIO.md) · **Plano do tech lead:** [`reports/00_plano_techlead.md`](reports/00_plano_techlead.md)

## Definição de inadimplência
**Mau = atraso de 60+ dias em alguma parcela que vence nos 12 primeiros meses do contrato.** São 96.114 contratos maduros, com 8,7% de maus.

## Resultados (teste out-of-time, contratos de mai–dez/2023, avaliado uma única vez)

| Métrica | Validação | **Teste** |
|---|---|---|
| AUC | 0,708 | **0,682** |
| Gini | 0,416 | **0,365** |
| KS | 0,313 | **0,273** |
| PR-AUC (aleatório ≈ taxa de maus) | 0,165 (0,076) | **0,171** (0,088) |
| Brier | 0,067 | **0,078** |

O histórico de pedidos e pagamentos agrega **+0,032 de AUC** (CV de 0,650 sem histórico para 0,682 com histórico).

**Política** (cutoff escolhido na validação pelo lucro máximo, com ganho de 10% e LGD de 45%):

| Faixa | PD | % do teste | Inadimplência observada | Decisão |
|---|---|---|---|---|
| A | < 3% | 9,5% | 2,1% | Aprovar |
| B | 3–6% | 46,2% | 5,5% | Aprovar |
| C | 6–10% | 23,7% | 11,0% | Aprovar |
| D | 10–20% | 15,9% | 13,9% | Aprovar com ajuste (spread de risco ≥ 6,8%) |
| E | > 20% (score < 454) | 4,8% | 26,1% | Recusar |

No teste: aprovação de 95,2%, inadimplência da carteira aprovada de **7,9% (contra 8,8%)** e lucro **+2,7%** sobre aprovar todos. Na submissão: 76,3% aprovar, 16,8% aprovar com ajuste e 6,9% recusar.

## Estrutura
```
dados/                 bases originais (versionadas, nunca alteradas)
src/
  config.py            caminhos, definição do alvo, premissas financeiras
  data/clean.py        tratamento de cada base + log de qualidade
  data/target.py       variável alvo (DPD por parcela)
  features/build.py    features point-in-time (treino e submissão pela mesma função)
  models/split.py      split out-of-time 70/15/15 + 5 folds agrupados por cliente
  models/train.py      Optuna + LightGBM + ablação
  evaluation/          métricas, calibração, teste, SHAP, PSI, equidade
  policy/              score 0–1000, faixas, cutoff por lucro, decisões e motivos
notebooks/01–05        exploração · separação · modelagem · avaliação · política
reports/               relatório, plano, métricas (json), figuras, previsões
tests/                 testes de tratamento, alvo, point-in-time e política
```

## Como reproduzir
```bash
py -3.12 -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python -m src.data.clean          # tratamento -> data/interim + reports/01_qualidade_dados.json
python -m src.data.target         # alvo -> data/interim/alvo.parquet
python -m src.features.build      # features -> data/processed/base_modelagem.parquet e base_submissao.parquet
python -m src.models.split        # split OOT -> data/processed/split_ids.parquet
python -m src.models.train        # Optuna (40 tentativas) + modelo final (~10 min)
python -m src.evaluation.final    # calibração + TESTE (rodar uma vez)
python -m src.policy.politica     # cutoff, faixas e reports/previsoes_submissao.csv
pytest
```

## Limitações
- O modelo discrimina de forma moderada (Gini de 0,37). Não há dados de bureau, e o cadastro é uma foto atual, não a da data de cada contrato.
- Os pedidos da submissão são ~4x maiores e têm prazo maior que os contratos do histórico (PSI da PD de 0,107, zona de atenção). É preciso monitorar e recalibrar com os primeiros desempenhos reais.
- O alvo só enxerga atraso em parcelas registradas. Contratos sem parcelas e pedidos recusados não têm desempenho (sem inferência de rejeitados).
- Ganho e LGD são premissas; a sensibilidade está em `reports/05_politica.json`.
