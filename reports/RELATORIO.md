# Relatório do projeto: modelo de inadimplência e política de crédito

**Case:** DS Accelerator (WeCogno), um grande banco brasileiro de crédito pessoa física.
**Entrega:** (1) um modelo que estima a probabilidade de inadimplência (PD) de cada pedido de crédito e (2) uma política que diz o que fazer com cada pedido.
**Resultado em uma frase:** o modelo separa bons e maus pagadores com Gini de 0,37 em dados futuros. Usado com a política proposta, ele reduz a inadimplência da carteira aprovada de 8,8% para 7,9%, aumenta o lucro em 2,7%, recusa só 4,8% dos pedidos e indica preço ajustado para outros 16%.

---

## 1. Como o projeto foi conduzido

O trabalho foi feito em dois papéis, nesta ordem:

1. **Tech lead (planejamento):** antes de escrever qualquer modelo, fixamos o problema, a definição de inadimplência, a forma de validar, as métricas com metas e o esboço da política ([`00_plano_techlead.md`](00_plano_techlead.md)). Isso impede o erro clássico de "ajustar a régua depois de ver o resultado".
2. **Cientista de dados sênior (execução):** o plano foi implementado em 5 etapas, cada uma com um módulo de código (`src/`) e um notebook explicativo (`notebooks/`):

| Etapa | Pergunta que responde | Código | Notebook |
|---|---|---|---|
| 1. Exploração | Os dados são confiáveis? O que precisa ser corrigido? | `src/data/clean.py` | `01_exploracao` |
| 2. Separação | O que é "inadimplir"? Com o que treinar e com o que testar? | `src/data/target.py`, `src/features/build.py`, `src/models/split.py` | `02_separacao` |
| 3. Modelagem | Qual o melhor LightGBM possível com esses dados? | `src/models/train.py` | `03_modelagem` |
| 4. Avaliação | O modelo funciona em dados que nunca viu? É estável e justo? | `src/evaluation/final.py` | `04_avaliacao` |
| 5. Política | Como transformar a PD em decisão e em dinheiro? | `src/policy/` | `05_politica` |

O padrão é o de um projeto de produção: lógica em módulos Python reutilizáveis, notebooks só para explicar, testes automatizados (`pytest`), um comando por etapa e todos os números salvos em arquivos versionados (`reports/*.json`).

---

## 2. Os dados e o tratamento

Recebemos quatro bases:

| Base | Conteúdo | Linhas |
|---|---|---|
| `base_cadastral` | Dados do cliente (renda, ocupação, escolaridade…) | 50.600 |
| `base_submissao` | Pedido mais recente de cada cliente (fev/2025), **o que precisamos escorar** | 50.400 |
| `historico_emprestimos` | Pedidos anteriores desde 2017 (aprovados, recusados, cancelados) | 211.944 |
| `historico_parcelas` | Pagamentos das parcelas dos contratos | 1.664.384 |

### Problemas encontrados e como foram tratados
As bases tinham sujeira proposital. **Tudo foi tratado antes de qualquer transformação**, e cada correção foi contada ([`01_qualidade_dados.json`](01_qualidade_dados.json)):

| Problema | Exemplo | Tratamento | Casos |
|---|---|---|---|
| Cliente duplicado | Mesmo `id_cliente` duas vezes, com renda "quebrada" na cópia | Fica o 1º registro (as cópias perturbadas estão no fim do arquivo) | 600 + 400 |
| Grafias diferentes | `MASCULINO`, `Feminino `, `nao`, `Credito rotativo`, `segunda feira` | Padronização (sem acento, minúsculas e espaços) para a forma mais frequente | todas as categóricas |
| "Não informado" | Valor textual que significa ausência | Vira nulo (o LightGBM trata nulo de forma nativa) | — |
| Renda em texto | `R$ 90.000,00`, `-49.832`, `não informado`, `0,00`, valores acima de R$ 5 mi | Conversão para número; ≤ 0 ou acima de 5 mi (há um salto de 2,25 mi para 5,1 mi) vira nulo | 300 |
| Data impossível | `31/02/1990`, `2025-13-01`, nascimento em 1901 ou 2030 | Vira nulo; data de pedido inválida recebe a data mais antiga (não vaza o futuro) | 149 + 50 |
| Hora impossível | `-1`, `25` | Vira nulo | 100 |
| Erro de escala | Crédito exatamente **100x** o valor do bem | Divisão por 100 | 63 |
| Família incoerente | Membros da família < filhos + 1 | Vira nulo | 198 |
| Decisão depois do 1º vencimento | Contrato "decidido" em 2025 com parcela vencendo em 2019 | Data reconstruída como 1º vencimento − 30 dias (mediana) | 198 |
| Parcela duplicada | Linhas idênticas | Removidas | 4.976 |

---

## 3. A variável alvo: o que é "inadimplir"?

O banco deixou a definição em aberto. Medimos o atraso (DPD, *days past due*) de cada parcela e comparamos alternativas:

| Janela | Contratos | 30+ dias | **60+ dias** | 90+ dias | Dos 30+, quantos chegam a 60+ |
|---|---|---|---|---|---|
| 6 meses | 108.106 | 10,2% | 5,8% | 3,2% | 57% |
| 12 meses | 93.726 | 15,1% | **8,7%** | 4,6% | 58% |

**Definição escolhida: mau = atraso de 60 dias ou mais em alguma parcela que vence nos 12 primeiros meses do contrato.**

Como explicar à banca:
- **Por que não 30 dias?** 42% de quem atrasa 30 dias se recupera antes de 60. É atraso operacional (boleto esquecido, salário que atrasou), não perda de crédito.
- **Por que não 90 dias (Basileia)?** Tem metade dos eventos e exige mais tempo de observação, o que tiraria do treino os contratos mais recentes.
- **Por que 12 meses?** É o prazo típico dos contratos (mediana de 12 parcelas) e o padrão de mercado para modelos de concessão.
- **Maturidade:** só entram contratos cuja janela (12 meses + 60 dias) terminou antes do fim dos dados (22/02/2025). Um contrato de dezembro de 2024 ainda não teve tempo de ficar inadimplente.

Resultado: **96.114 contratos aprovados com 8,68% de maus**, com taxa estável ao longo dos anos (6% a 12%).

---

## 4. Features: o que o modelo pode ver

A regra mais importante do projeto é ser ***point-in-time***: cada variável usa só o que o banco sabia **no instante do pedido**. Usar uma parcela paga depois do pedido seria "colar na prova": o modelo pareceria ótimo e falharia em produção. Um teste automatizado garante isso (`test_features_de_parcelas_sao_point_in_time`).

Treino e submissão passam **pela mesma função**, então as variáveis são idênticas nos dois casos. São 47 variáveis em quatro blocos:

| Bloco | Variáveis | Exemplo de leitura |
|---|---|---|
| **Contrato** (só o que a submissão também tem) | tipo, valor do crédito, valor do bem, parcela, prazo implícito (crédito ÷ parcela), crédito ÷ bem, dia e hora | Prazo mais longo → mais risco |
| **Cadastro** | idade na data do pedido, renda, renda per capita, parcela ÷ renda, crédito ÷ renda, ocupação, escolaridade, moradia, nota da região | — |
| **Histórico de pedidos** | nº de pedidos, aprovados, recusados, cancelados, recusas por "histórico de crédito", pedidos nos últimos 12 meses, tempo de relacionamento | Mais contratos aprovados → menos risco |
| **Comportamento de pagamento** | atraso médio e máximo, % de parcelas pagas com atraso (total e últimos 12 meses), parcelas vencidas em aberto, dias médios de antecipação, % do valor pago | Quem paga antes do vencimento tem menos risco |

**`sexo` foi excluída do modelo** por decisão de política (não discriminação, LGPD). Ela é usada só para auditar se o modelo trata homens e mulheres de forma equivalente (seção 6.4).

---

## 5. Validação e modelagem

### 5.1 Split fora do tempo (*out-of-time*)
O modelo vai escorar pedidos **futuros**, então também é avaliado no futuro:

| Conjunto | Período | Contratos | Taxa de maus | Uso |
|---|---|---|---|---|
| Treino | fev/2017 – out/2022 | 67.318 | 8,9% | Ajuste do modelo (validação cruzada de 5 folds) |
| Validação | out/2022 – mai/2023 | 14.459 | 7,6% | Calibração da PD e escolha do cutoff |
| Teste | mai/2023 – dez/2023 | 14.337 | 8,8% | **Uma única avaliação final** |

Os folds da validação cruzada são **agrupados por cliente**: um cliente nunca aparece em dois folds. Sem isso, o modelo "reconheceria" o cliente e a métrica ficaria inflada.

### 5.2 LightGBM + Optuna
- **LightGBM** é um conjunto de árvores de decisão em que cada árvore corrige os erros das anteriores (*gradient boosting*). Lida bem com nulos e relações não lineares, é rápido para responder em tempo real e permite explicar cada decisão.
- **Optuna** testou 40 combinações de hiperparâmetros, buscando a maior AUC média nos 5 folds, com *early stopping* (para de adicionar árvores quando a validação para de melhorar).
- Melhor resultado: **AUC de 0,682 na validação cruzada**, com 102 árvores.

### 5.3 O que agrega valor (ablação)
| Modelo | AUC (CV) |
|---|---|
| Só cadastro + contrato | 0,650 |
| **+ histórico de pedidos e pagamentos** | **0,682** |

O histórico interno do banco é o que mais diferencia o risco. Clientes **sem histórico de pagamento** têm 14,0% de inadimplência, contra 6,7% de quem já tem relacionamento.

### 5.4 Calibração
O LightGBM ordena bem, mas a "probabilidade" que ele devolve não precisa bater com a realidade. Aplicamos a **calibração de Platt** na validação: PD = sigmoide(a · log-odds + b), com a = 1,39 e b = 0,90. A ordenação não muda (mesma AUC); só a escala da PD é corrigida.

---

## 6. Avaliação: como ler as métricas

### 6.1 Resultados

| Métrica | O que significa (em linguagem simples) | Validação | **Teste** | Meta |
|---|---|---|---|---|
| **AUC** | Sorteie um bom e um mau pagador: em quantos % dos casos o modelo dá risco maior ao mau? 50% é uma moeda, 100% é perfeito | 0,708 | **0,682** | — |
| **Gini** | A mesma informação que a AUC, em escala de 0 (aleatório) a 1 (perfeito): Gini = 2·AUC − 1 | 0,416 | **0,365** | ≥ 0,40 |
| **KS** | Maior distância entre a curva acumulada de bons e a de maus. Indica o quanto as duas populações se separam | 0,313 | **0,273** | ≥ 0,30 |
| **PR-AUC** | Precisão média ao "caçar" maus. Comparar com a taxa de maus (o resultado de um chute) | 0,165 | **0,171** (2x o chute de 0,088) | — |
| **Brier** | Erro médio entre a PD prevista e o que aconteceu (0 = perfeito) | 0,067 | **0,078** | — |

**Leitura honesta:** na validação o modelo bateu as metas (Gini 0,42, KS 0,31). No teste ficou um pouco abaixo (Gini 0,37, KS 0,27). É um modelo de **poder moderado**, coerente com os dados disponíveis:
- não há dados de bureau (Serasa/SPC), que costumam ser os mais preditivos em crédito;
- o cadastro é uma foto **atual**: para contratos de 2018, a renda e a ocupação podem ter mudado;
- a melhor variável sozinha tem AUC de apenas 0,61. Testamos regularização mais forte e novas variáveis (endividamento ativo, recusas recentes) e a AUC não passou de 0,682, então o limite é a informação disponível, não o algoritmo.

Mesmo assim, o modelo **ordena o risco de forma consistente**: a inadimplência sobe de 2,1% na faixa A para 26,1% na faixa E (12 vezes mais), e isso é o que a política precisa.

![ROC e calibração](figures/04_roc_calibracao.png)

**Calibração no teste:** a PD média prevista (7,4%) ficou abaixo da taxa real (8,8%). O período de validação usado para calibrar teve menos inadimplência (7,6%) que o teste. Em produção isso se resolve com **recalibração periódica**: o modelo não muda, só os coeficientes a e b.

### 6.2 O que pesa na decisão (SHAP)

![SHAP](figures/04_shap_global.png)

As contribuições SHAP medem quanto cada variável empurra a PD de cada cliente para cima ou para baixo. Os principais fatores:
1. **Antecipação de pagamento:** quem costuma pagar antes do vencimento tem menos risco.
2. **Prazo implícito:** contratos mais longos têm mais risco (no quartil de prazo mais longo, 11,6% de maus contra 7,6% no mais curto).
3. **Atrasos anteriores** (% de parcelas atrasadas, no total e nos últimos 12 meses).
4. **Relacionamento:** mais contratos aprovados e mais tempo de casa → menos risco.
5. **Comprometimento de renda:** crédito ÷ renda.

Todos fazem sentido de negócio, o que dá segurança para usar o modelo.

### 6.3 Estabilidade (PSI)
O PSI compara a distribuição de uma variável entre duas populações. Abaixo de 0,10 é estável; entre 0,10 e 0,25 pede atenção; acima de 0,25 é uma mudança relevante.

- **PSI da PD entre o teste e a submissão: 0,107** (atenção).
- Os pedidos atuais são **~4x maiores** (crédito mediano de R$ 450 mil contra R$ 93 mil no histórico) e têm **prazo mais longo** (mediana de 20 parcelas contra 9,5).
- Testamos tirar os valores do contrato do modelo. A AUC caiu (0,682 → 0,673) e o PSI **piorou** (0,107 → 0,153), porque o histórico dos clientes também mudou: a submissão traz o pedido mais recente, então os clientes têm mais histórico. **Decisão: manter o modelo completo e monitorar.**

### 6.4 Equidade
| Grupo (teste) | Clientes | Inadimplência real | PD média | AUC |
|---|---|---|---|---|
| Feminino | 9.434 | 8,9% | 7,3% | 0,675 |
| Masculino | 4.884 | 8,6% | 7,7% | 0,699 |

O modelo funciona de forma parecida nos dois grupos. A PD subestima um pouco mais o risco das mulheres (1,6 pontos contra 0,9), então não há penalização indevida das mulheres.

---

## 7. Política de crédito

### 7.1 Da PD ao score
**Score = 600 + 57,7 · ln(odds bom:mau ÷ 50)**, limitado entre 0 e 1000. Cada **40 pontos a mais dobram** as chances de bom pagamento. É a escala que a área de crédito já conhece (maior = melhor).

### 7.2 Onde cortar? (cutoff pelo lucro)
Para cada contrato aprovado:
- se o cliente **paga**, o banco ganha **10% do valor** (margem líquida, premissa);
- se **não paga**, perde **45% do valor** (LGD de Basileia para crédito sem garantia).

Logo, vale aprovar enquanto PD × 45% < (1 − PD) × 10%, ou seja, **PD < 18,2%** (ponto de equilíbrio). Na validação, o lucro máximo ficou em **PD = 20%** (score 454), bem perto da teoria.

![Lucro x cutoff](figures/05_lucro_cutoff.png)

### 7.3 Faixas e decisões

| Faixa | PD | % (teste) | Inadimplência real | Spread mínimo de risco | **Decisão** |
|---|---|---|---|---|---|
| A | < 3% | 9,5% | 2,1% | 1,3% | **Aprovar** (condições padrão) |
| B | 3–6% | 46,2% | 5,5% | 2,0% | **Aprovar** |
| C | 6–10% | 23,7% | 11,0% | 3,9% | **Aprovar** |
| D | 10–20% | 15,9% | 13,9% | 6,8% | **Aprovar com ajuste:** cobrar o spread de risco, reduzir o valor ou exigir entrada |
| E | > 20% | 4,8% | 26,1% | 15,3% | **Recusar** |

O **spread mínimo de risco** = PD × LGD ÷ (1 − PD) é a taxa extra, em % do valor, que paga a perda esperada. Ele dá à mesa de crédito um número objetivo para precificar a faixa D.

![Faixas](figures/05_faixas_teste.png)

### 7.4 Resultado simulado no teste

| Indicador | Aprovar todos | **Política** |
|---|---|---|
| Aprovação | 100% | **95,2%** |
| Inadimplência da carteira aprovada | 8,8% | **7,9%** (−10%) |
| Inadimplência dos recusados | — | 26,1% (3x a média) |
| Lucro | base | **+2,7%** |

### 7.5 E se o banco quiser reduzir mais a inadimplência?
O objetivo declarado do banco é reduzir a inadimplência. O cutoff de lucro máximo reduz pouco, porque recusar custa os bons clientes que estão junto. O comitê pode escolher outro ponto, sabendo o custo:

| Cutoff (PD) | Aprovação | Inadimplência dos aprovados | Maus barrados | Bons perdidos | Lucro vs aprovar todos |
|---|---|---|---|---|---|
| 10,5% | 81,6% | 6,9% | 36,3% | 16,6% | −2,8% |
| 12,5% | 87,9% | 7,4% | 26,3% | 10,7% | −1,4% |
| 15% | 91,3% | 7,6% | 21,4% | 7,5% | +1,0% |
| **20% (recomendado)** | **95,2%** | **7,9%** | **14,1%** | **3,9%** | **+2,7%** |
| 25% | 97,8% | 8,4% | 7,0% | 1,7% | +1,4% |

Com as premissas atuais, cortar mais que ~15% **reduz o lucro**. A sensibilidade em `05_politica.json` mostra que o cutoff ótimo acompanha ganho ÷ (ganho + LGD). Se finanças revisar as premissas, a política se ajusta **sem retreinar o modelo**.

### 7.6 Aplicação na `base_submissao`
Arquivo [`previsoes_submissao.csv`](previsoes_submissao.csv): uma linha por cliente com `pd`, `score`, `faixa`, `decisao`, `spread_risco_min` e os **3 motivos** que mais aumentaram o risco (contribuições SHAP). Os motivos permitem explicar a decisão ao cliente e atendem ao direito de revisão de decisões automatizadas (LGPD, art. 20).

| Decisão | % dos 50.000 pedidos |
|---|---|
| Aprovar | 76,3% |
| Aprovar com ajuste | 16,8% |
| Recusar | 6,9% |

---

## 8. Como colocar em produção

1. **Escoragem em tempo real:** o pedido chega, as features são calculadas com `src/features/build.py` (a mesma função do treino) e o modelo devolve PD, score, faixa, decisão e motivos em milissegundos.
2. **Monitoramento mensal:** PSI da PD e das principais variáveis (alerta acima de 0,10, ação acima de 0,25), taxa de aprovação por faixa e inadimplência observada por safra.
3. **Recalibração** de a e b assim que houver desempenho dos novos contratos (60 dias após o vencimento das primeiras parcelas, para sinais precoces).
4. **Retreino** anual ou quando o PSI passar de 0,25.
5. **Grupo de controle:** aprovar uma pequena amostra aleatória da faixa E para medir o desempenho dos recusados e corrigir o viés de seleção.

---

## 9. Limitações (e próximos passos)

| Limitação | Próximo passo |
|---|---|
| Sem dados de bureau | Integrar Serasa/SPC/SCR: é o maior ganho esperado de poder preditivo |
| Cadastro é uma foto atual | Guardar o cadastro de cada data de pedido |
| Treino só com aprovados (viés de seleção) | Grupo de controle e inferência de rejeitados |
| O alvo só vê parcelas registradas; 6,7% dos aprovados não têm parcelas | Integrar o status de cobrança/baixa do contrato |
| Ganho e LGD são premissas fixas | Validar com finanças; LGD por produto |
| Pedidos atuais diferentes do histórico (PSI 0,107) | Monitorar e recalibrar com as primeiras safras |

---

## 10. Perguntas prováveis da banca

**Por que LightGBM e não regressão logística?** O LightGBM captura relações não lineares e interações (por exemplo, prazo longo pesa mais para quem não tem histórico), lida com nulos sem imputação e continua explicável via SHAP, com motivos por cliente. Foi a escolha definida para o projeto.

**Uma AUC de 0,68 é boa?** É moderada. Em concessão com bureau, o mercado costuma ver de 0,70 a 0,80. Sem bureau e com cadastro desatualizado, 0,68 é coerente, e a política ainda gera lucro e reduz a inadimplência. Mais importante que a AUC isolada: as faixas são monotônicas (de 2% a 26%) e a PD é calibrável.

**Como garantiram que não houve vazamento de dados?** (1) Features point-in-time, com teste automatizado. (2) Split por data: o teste é o futuro. (3) Folds agrupados por cliente. (4) O teste foi avaliado uma vez, e nada foi ajustado depois dele.

**Por que a calibração no teste não ficou perfeita?** Ela foi ajustada na validação, um período com menos inadimplência (7,6%) que o teste (8,8%). É o comportamento esperado de crédito ao longo do tempo, e por isso o plano de produção prevê recalibração periódica.

**Por que tirar o sexo?** Discriminação por gênero não é aceitável em concessão. Mostramos também que o modelo sem a variável tem desempenho parecido nos dois grupos.

**O que é o "aprovar com ajuste"?** Clientes com PD entre 10% e 20% ainda dão lucro, mas a margem é pequena. O banco aprova com preço que cubra o risco (spread mínimo calculado por cliente), valor menor ou entrada.

---

## Reprodução
Comandos no [`README.md`](../README.md). Os números deste relatório vêm de `reports/01_qualidade_dados.json`, `03_modelagem.json`, `04_avaliacao.json` e `05_politica.json`.
