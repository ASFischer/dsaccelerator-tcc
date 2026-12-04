# Relatório do projeto: modelo de inadimplência e política de crédito

**Case:** DS Accelerator (WeCogno), um grande banco brasileiro de crédito pessoa física.
**Entrega:** (1) um modelo que estima a probabilidade de inadimplência (PD) de cada pedido de crédito e (2) uma política que diz o que fazer com cada pedido.
**Resultado em uma frase:** o modelo separa bons e maus pagadores com Gini de 0,37 em dados futuros. Usado com a política proposta, ele reduz a inadimplência da carteira aprovada de 8,8% para 7,9% e aumenta o lucro em 2,7%. Para isso, recusa só 4,8% dos pedidos e indica preço ajustado para outros 18%.

---

## 1. Como o projeto foi conduzido

O trabalho foi feito em dois papéis, nesta ordem:

1. **Tech lead (planejamento):** antes de escrever qualquer modelo, fixamos o problema, a definição de inadimplência, a forma de validar, as métricas com metas e o esboço da política ([`00_plano_techlead.md`](00_plano_techlead.md)). Isso evita o erro clássico de "ajustar a régua depois de ver o resultado".
2. **Cientista de dados sênior (execução):** o plano foi implementado em 5 etapas, cada uma com um módulo de código em `src/` e um notebook explicativo em `notebooks/`:

| Etapa | Pergunta que responde | Código | Notebook |
|---|---|---|---|
| 1. Exploração | Os dados são confiáveis? O que precisa ser corrigido? | `src/clean.py` | `01_exploracao` |
| 2. Separação | O que é "inadimplir"? Com o que treinar e com o que testar? | `src/target.py`, `src/features.py`, `src/split.py` | `02_separacao` |
| 3. Modelagem | Qual o melhor LightGBM possível com esses dados? | `src/train.py` | `03_modelagem` |
| 4. Avaliação | O modelo funciona em dados que nunca viu? É estável e justo? | `src/evaluation.py`, `src/metrics.py` | `04_avaliacao` |
| 5. Política | Como transformar a PD em decisão e em dinheiro? | `src/scorecard.py`, `src/politica.py` | `05_politica` |

O padrão é o de um projeto de produção: a lógica fica em módulos Python reutilizáveis, os notebooks servem só para explicar, há testes automatizados (`pytest`), um comando por etapa, e todos os números ficam salvos em arquivos versionados (`reports/*.json`).

---

## 2. Os dados e o tratamento

Recebemos quatro bases:

| Base | Conteúdo | Linhas |
|---|---|---|
| `base_cadastral` | Dados do cliente (renda, ocupação, escolaridade…) | 50.600 |
| `base_submissao` | Pedido mais recente de cada cliente (fev/2025): **é o que precisamos escorar** | 50.400 |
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
| Data impossível | `31/02/1990`, `2025-13-01`, nascimento em 1901, 2012 ou 2030 | Vira nulo; data de pedido inválida recebe a data mais antiga (não vaza o futuro) | 149 + 50 |
| Hora impossível | `-1`, `25` | Vira nulo | 100 |
| Erro de escala | Crédito **mais de 20x** o valor do bem (entre 84x e 153x; o normal é até 1,5x e não há casos entre 3x e 20x) | Divisão por 100 | 63 |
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

Treino e submissão passam **pela mesma função**, então as variáveis são idênticas nos dois casos. O modelo usa 45 variáveis em quatro blocos:

| Bloco | Variáveis | Exemplo de leitura |
|---|---|---|
| **Contrato** (só o que a submissão também tem) | tipo, parcela, prazo implícito (crédito ÷ parcela), crédito ÷ bem, dia e hora | Prazo mais longo → mais risco |
| **Cadastro** | idade na data do pedido, renda, renda per capita, parcela ÷ renda, crédito ÷ renda, ocupação, escolaridade, moradia, nota da região | — |
| **Histórico de pedidos** | nº de pedidos, aprovados, recusados, cancelados, recusas por "histórico de crédito", pedidos nos últimos 12 meses, tempo de relacionamento | Mais contratos aprovados → menos risco |
| **Comportamento de pagamento** | atraso médio e máximo, % de parcelas pagas com atraso (total e últimos 12 meses), parcelas vencidas em aberto, dias médios de antecipação, % do valor pago | Quem paga antes do vencimento tem menos risco |

Variáveis que ficaram de fora:
- **`sexo`**, por decisão de política (não discriminação, LGPD). Ela é usada só para auditar se o modelo trata homens e mulheres de forma equivalente (seção 6.4).
- **`valor_bem` e `valor_credito`**, porque não têm poder preditivo e são as que mais mudaram entre o histórico e a submissão (seção 6.3). As razões construídas com elas (crédito ÷ bem, crédito ÷ renda, prazo implícito) continuam no modelo.

---

## 5. Validação e modelagem

### 5.1 Split fora do tempo (*out-of-time*)
O modelo vai escorar pedidos **futuros**, então também é avaliado no futuro:

| Conjunto | Período | Contratos | Taxa de maus | Uso |
|---|---|---|---|---|
| Treino | fev/2017 – out/2022 | 67.318 | 8,9% | Escolha dos hiperparâmetros (validação cruzada de 5 folds) |
| Validação | out/2022 – mai/2023 | 14.459 | 7,6% | Decisões de modelagem, calibração da PD e escolha do cutoff |
| Teste | mai/2023 – dez/2023 | 14.337 | 8,8% | **Avaliação final**, sem ajuste nenhum depois dela |

Os folds da validação cruzada são **agrupados por cliente**: um cliente nunca aparece em dois folds. Sem isso, o modelo "reconheceria" o cliente e a métrica ficaria inflada.

### 5.2 LightGBM + Optuna
- **LightGBM** é um conjunto de árvores de decisão em que cada árvore corrige os erros das anteriores (*gradient boosting*). Lida bem com nulos e relações não lineares, é rápido para responder em tempo real e permite explicar cada decisão.
- **Optuna** testou 40 combinações de hiperparâmetros, buscando a maior AUC média nos 5 folds, com *early stopping* (para de adicionar árvores quando a validação cruzada para de melhorar por 100 árvores seguidas).
- Melhor resultado: **AUC de 0,682 na validação cruzada**, com 109 árvores.

### 5.3 O que agrega valor (ablação)
| Modelo | AUC (CV) |
|---|---|
| Só cadastro + contrato | 0,647 |
| **+ histórico de pedidos e pagamentos** | **0,682** |

O histórico interno do banco é o que mais diferencia o risco. Clientes **sem histórico de pagamento** têm 11,7% de inadimplência, contra 6,3% de quem já tem relacionamento.

### 5.4 Modelo final: treino + validação
Depois de escolher os hiperparâmetros, o modelo final é **retreinado com treino + validação** (contratos até mai/2023). A decisão foi tomada antes de olhar o teste, com base nesta evidência da validação: tirar do treino os 20% de contratos mais recentes derruba a AUC da validação de 0,708 para 0,698. Em crédito, o dado mais recente é o que melhor prevê o período seguinte. No teste, o retreino levou a AUC de 0,682 para 0,686.

### 5.5 Calibração
O LightGBM ordena bem, mas a "probabilidade" que ele devolve não precisa bater com a realidade. Aplicamos a **calibração de Platt**: PD = sigmoide(a · log-odds + b), com a = 1,16 e b = 0,40. Como o modelo final já viu a validação, a calibração usa as **previsões fora da amostra** dela (cada contrato é previsto por um modelo que não o viu, em 5 folds agrupados por cliente). A ordenação não muda (mesma AUC); só a escala da PD é corrigida.

---

## 6. Avaliação: como ler as métricas

### 6.1 Resultados

O funcionamento de cada métrica, com fórmula e exemplo, está no [Apêndice A](#apêndice-a-como-funciona-cada-métrica).

| Métrica | O que significa (em linguagem simples) | Validação* | **Teste** | Meta |
|---|---|---|---|---|
| **AUC** | Sorteie um bom e um mau pagador: em quantos % dos casos o modelo dá risco maior ao mau? 50% é uma moeda, 100% é perfeito | 0,706 | **0,686** | — |
| **Gini** | A mesma informação que a AUC, em escala de 0 (aleatório) a 1 (perfeito): Gini = 2·AUC − 1 | 0,411 | **0,371** | ≥ 0,40 |
| **KS** | Maior distância entre a curva acumulada de bons e a de maus. Indica o quanto as duas populações se separam | 0,310 | **0,276** | ≥ 0,30 |
| **PR-AUC** | Precisão média ao "caçar" maus. Comparar com a taxa de maus (o resultado de um chute) | 0,165 (chute: 0,076) | **0,173** (chute: 0,088) | — |
| **Brier** | Erro médio entre a PD prevista e o que aconteceu (0 = perfeito) | 0,067 | **0,077** | — |

\* Na validação, as previsões são fora da amostra (seção 5.5).

**Leitura honesta:** na validação o modelo bate as metas (Gini 0,41, KS 0,31). No teste fica abaixo (Gini 0,37, KS 0,28). A seção 6.5 mostra tudo o que foi tentado para chegar às metas. É um modelo de **poder moderado**, coerente com os dados disponíveis:
- não há dados de bureau (Serasa/SPC), que costumam ser os mais preditivos em crédito;
- o cadastro é uma foto **atual**: para contratos de 2018, a renda e a ocupação podem ter mudado;
- a melhor variável sozinha tem AUC de apenas 0,61.

Mesmo assim, o modelo **ordena o risco de forma consistente**: a inadimplência sobe de 2,3% na faixa A para 25,9% na faixa E (11 vezes mais), e é isso que a política precisa.

![ROC e calibração](figures/04_roc_calibracao.png)

**Calibração no teste:** a PD média prevista (7,4%) ficou abaixo da taxa real (8,8%). O período de validação usado para calibrar teve menos inadimplência (7,6%) que o teste. Em produção isso se resolve com **recalibração periódica**: o modelo não muda, só os coeficientes a e b.

Dois pontos que a banca pode notar:
- **A calibração quase não mudou o teste:** o Brier foi de 0,0775 (sem calibração) para 0,0774 (com Platt). O problema do teste é a mudança do nível de inadimplência, e nenhuma calibração feita com dados do passado corrige isso.
- **A subestimação está nas faixas do meio:** na faixa B, a PD média é 4,3% e a inadimplência observada é 5,9%; na faixa C, 7,9% contra 10,2%. Nas faixas A, D e E, a PD fica perto do observado. Como B e C são 62% da carteira, o spread de risco calculado para elas sai baixo enquanto o modelo não for recalibrado.

### 6.2 O que pesa na decisão (SHAP)

![SHAP](figures/04_shap_global.png)

As contribuições SHAP medem quanto cada variável empurra a PD de cada cliente para cima ou para baixo. Os principais fatores:
1. **Antecipação de pagamento:** quem costuma pagar antes do vencimento tem menos risco.
2. **Atrasos anteriores** (% de parcelas pagas com atraso, no total e nos últimos 12 meses).
3. **Prazo implícito:** contratos mais longos têm mais risco (no quartil de prazo mais longo, 11,4% de maus, contra 6,6% no mais curto).
4. **Relacionamento:** mais contratos aprovados e mais crédito já concedido → menos risco.
5. **Comprometimento de renda:** crédito ÷ renda.

Todos fazem sentido de negócio, o que dá segurança para usar o modelo.

### 6.3 Estabilidade (PSI): a submissão é diferente do histórico
O PSI compara a distribuição de uma variável entre duas populações. Abaixo de 0,10 é estável; entre 0,10 e 0,25 pede atenção; acima de 0,25 é uma mudança relevante.

- **PSI da PD entre o teste e a submissão: 0,107** (atenção).
- **O PSI das variáveis é muito maior que o da PD.** Entre o treino e a submissão: `credito_sobre_renda` 3,48, `prazo_implicito` 1,83, `hist_qtd_pedidos` 1,61, `parcela_sobre_renda` 1,58, `valor_parcela` 1,40. O PSI da PD fica baixo porque as mudanças se compensam: contratos maiores puxam o risco para cima, e mais histórico o puxa para baixo.

**De onde vem a diferença.** São duas causas:
1. **A submissão parece mais com os pedidos recusados do que com os aprovados.** O modelo aprende só com contratos aprovados, porque só eles têm pagamento para observar. Mas a submissão é de *pedidos*, que ainda vão ser decididos:

| Em 2024 (histórico) | Valor do bem (mediana) | Prazo (mediana) |
|---|---|---|
| Pedidos aprovados | R$ 116 mil | 11 parcelas |
| Pedidos recusados | R$ 360 mil | 20 parcelas |
| Pedidos cancelados | R$ 360 mil | 24 parcelas |
| **Submissão (fev/2025)** | **R$ 450 mil** | **20 parcelas** |

2. **Os clientes da submissão têm mais histórico:** a submissão traz o pedido mais recente de cada cliente. Só 7,5% deles não têm histórico de pagamento, contra 43% nos contratos de treino.

**Os valores não estão fora do que o modelo conhece:** nenhum pedido da submissão passa do maior valor visto no treino, e só 2% a 5% passam do percentil 99. O que muda é a concentração. A mediana da submissão fica no percentil 84 do treino para o valor do bem, no 89 para crédito ÷ renda e no 82 para o prazo. O modelo conhece esses casos, mas viu poucos deles.

**Quanto essas variáveis pesam no modelo?** Medimos só com a CV e a validação (o teste ficou guardado). Uma variável por vez, com os hiperparâmetros do modelo original:

| Variável | PSI treino → submissão | AUC sozinha (0,5 = nada) | Peso no SHAP | AUC da CV sem ela (base: 0,6825) | Decisão |
|---|---|---|---|---|---|
| `valor_bem` | 3,55 | 0,516 | 3,5% | 0,6822 | **Sai** |
| `valor_credito` | 2,61 | 0,516 | 1,5% | 0,6820 | **Sai** |
| `credito_sobre_renda` | 3,48 | 0,509 | 3,4% | 0,6809 | Fica |
| `prazo_implicito` | 1,83 | 0,573 | 8,1% (2º lugar) | 0,6781 | Fica |

E em grupo, com os hiperparâmetros atuais (notebook 03):

| Modelo | Variáveis | AUC da CV | AUC da validação | PSI da PD validação → submissão |
|---|---|---|---|---|
| Com `valor_bem` e `valor_credito` | 47 | 0,6818 | 0,7078 | 0,078 |
| **Atual (sem as duas)** | **45** | **0,6825** | **0,7089** | **0,099** |
| Sem nenhuma variável de valor ou razão | 40 | 0,6726 | 0,7002 | 0,168 |

- `valor_bem` e `valor_credito` **saem**: sozinhas não separam bons de maus, e o modelo sem as duas fica igual ou um pouco melhor na CV e na validação. Efeito colateral: o PSI da PD sobe um pouco (0,078 → 0,099, ainda abaixo de 0,10), porque elas compensavam parte da mudança no histórico dos clientes. Como não têm poder preditivo, a regra "sem peso, sai" vale mais que essa compensação.
- `prazo_implicito` **fica**: é a variável de contrato com mais sinal, e tirá-la custa AUC.
- `credito_sobre_renda` **fica**: sozinha é fraca, mas combinada com as outras ajuda (tirá-la custa 0,0016 de AUC na CV).
- Tirar todas as variáveis de valor **piora** a AUC e também o PSI da PD (0,168). Isso acontece porque o histórico dos clientes também mudou, e sem as variáveis de contrato não há o que compense essa mudança.

**Decisão:** ficar com o modelo de 45 variáveis e tratar a diferença de população com monitoramento, recalibração e um grupo de controle (seção 8). A causa de fundo, treinar só com aprovados, não se resolve tirando variáveis.

### 6.4 Equidade
| Grupo (teste) | Clientes | Inadimplência real | PD média | AUC |
|---|---|---|---|---|
| Feminino | 9.434 | 8,9% | 7,3% | 0,678 |
| Masculino | 4.884 | 8,6% | 7,7% | 0,704 |

O modelo funciona de forma parecida nos dois grupos. A PD subestima um pouco mais o risco das mulheres (1,6 ponto contra 0,9), então não há penalização indevida das mulheres.

### 6.5 Metas de Gini e KS: o que foi tentado
As metas (Gini ≥ 0,40 e KS ≥ 0,30) foram atingidas na validação, mas não no teste. Para não "ajustar o modelo ao teste", toda tentativa foi julgada na validação cruzada e na validação. O teste foi lido só no fim, com a configuração já escolhida.

| Tentativa | Julgada em | Resultado | Adotada? |
|---|---|---|---|
| 14 variáveis novas do histórico: recusas recentes, recusas por pontuação, contratos ativos, parcela ativa ÷ renda, renegociação, pagamento parcial, atraso nas últimas 6 parcelas, valor concedido ÷ solicitado, faixa de preço dos contratos anteriores | CV + validação | AUC da CV entre 0,681 e 0,6825 (base: 0,6825); a validação melhora no máximo +0,002, dentro do ruído | Não |
| Tirar `valor_bem` e `valor_credito` | CV + validação | CV igual; validação +0,001 | **Sim** |
| Treinar só com dados a partir de 2019, 2020 ou 2021 | validação | 0,709 / 0,703 / 0,703 (base: 0,708) | Não |
| Dar mais peso aos contratos recentes | validação | 0,707 a 0,709 | Não |
| Mais árvores (150, 250, 400) | validação | 0,709 / 0,708 / 0,705 | Não |
| Retreinar o modelo final com treino + validação | evidência na validação (−0,009 sem o dado recente) | **Teste: AUC 0,682 → 0,686; Gini 0,364 → 0,371; KS 0,275 → 0,276** | **Sim** |

**Conclusão:** com as informações disponíveis, o modelo parou em Gini 0,37 e KS 0,28 no teste. Variáveis novas, outros recortes de tempo e mais árvores não acrescentaram sinal. O limite está na informação, não no algoritmo. O teste também é um período mais difícil (8,8% de maus, contra 7,6% na validação). O caminho para as metas é **trazer informação nova**: bureau de crédito (Serasa, SPC, SCR do Banco Central), cadastro atualizado na data de cada pedido e desempenho dos pedidos recusados (grupo de controle). Mudar a definição de inadimplência para subir a métrica seria ajustar a régua e foi descartado.

---

## 7. Política de crédito: o que fazer com cada pedido

Esta seção explica a política sem jargão. A ideia em uma frase: **o banco aprova enquanto o lucro esperado do cliente for positivo, cobra mais de quem tem lucro pequeno e recusa quem, em média, dá prejuízo.**

### 7.1 Passo 1: a chance de não pagar (PD)
Para cada pedido, o modelo dá uma **PD**, a probabilidade de o cliente atrasar 60 dias ou mais no primeiro ano. PD de 5% quer dizer: de 100 clientes com esse perfil, cerca de 5 não vão pagar e 95 vão.

### 7.2 Passo 2: quanto o banco ganha e quanto perde
Imagine um empréstimo de **R$ 100 mil**. Usamos duas premissas (que a área de finanças pode trocar em `src/config.py`):
- se o cliente **paga**, o banco ganha **R$ 10 mil** (10% do valor: margem líquida dos juros);
- se o cliente **não paga**, o banco perde **R$ 45 mil** (45% do valor: o que não se recupera depois da cobrança, número de Basileia para crédito sem garantia).

Um mau pagador apaga o lucro de 4,5 bons pagadores. Por isso o resultado esperado de cada cliente depende muito da PD:

| PD do cliente | Ganho esperado (bons) | Perda esperada (maus) | **Resultado esperado** |
|---|---|---|---|
| 2% | 98% × R$ 10 mil = R$ 9.800 | 2% × R$ 45 mil = R$ 900 | **+R$ 8.900** |
| 5% | R$ 9.500 | R$ 2.250 | **+R$ 7.250** |
| 10% | R$ 9.000 | R$ 4.500 | **+R$ 4.500** |
| **18,2%** | R$ 8.180 | R$ 8.190 | **≈ R$ 0 (ponto de equilíbrio)** |
| 25% | R$ 7.500 | R$ 11.250 | **−R$ 3.750** |
| 40% | R$ 6.000 | R$ 18.000 | **−R$ 12.000** |

Conta do ponto de equilíbrio: ganho ÷ (ganho + perda) = 10 ÷ (10 + 45) = **18,2%**. Abaixo dele, aprovar compensa; acima, aprovar dá prejuízo em média.

### 7.3 Passo 3: onde fica o corte na prática
Na teoria, o corte é 18,2%. Na prática, a PD é uma estimativa. Então testamos todos os cortes na **validação**, de 10,5% a 50%, e calculamos o lucro real de cada um com quem de fato pagou ou não. O maior lucro ficou no **corte de PD 19,5%**, muito perto da teoria.

| Corte (PD) | % aprovado | Lucro vs aprovar todos (validação) |
|---|---|---|
| 10,5% | 79,6% | −3,8% |
| 15% | 90,9% | +1,3% |
| **19,5%** | **94,5%** | **+2,8%** |
| 25% | 97,4% | +0,9% |
| 30% | 99,3% | +0,1% |

Cortar **muito apertado** recusa bons clientes demais e perde o lucro deles. Cortar **muito frouxo** aprova maus demais. O ponto ótimo fica entre os dois.

![Lucro x cutoff](figures/05_lucro_cutoff.png)

### 7.4 Passo 4: da PD ao score
Para a área de crédito, a PD vira um **score de 0 a 1000**, em que maior = melhor. É só outra escala para o mesmo número. Score = 600 + 57,7 · ln(odds ÷ 50), em que odds = (1 − PD) ÷ PD, ou seja, quantos bons existem para cada mau. A regra prática é: **a cada 40 pontos a mais, a chance de ser bom pagador em relação a mau dobra.**

| PD | 2,5% | 3% | 6% | 10% | 19,5% (corte) |
|---|---|---|---|---|---|
| Score | 586 | 575 | 533 | 501 | **456** |

### 7.5 Passo 5: as cinco faixas e o que fazer em cada uma

| Faixa | PD | Score | % dos pedidos (teste) | Inadimplência real (teste) | **O que o banco faz** |
|---|---|---|---|---|---|
| A | < 3% | > 575 | 15,3% | 2,3% | **Aprovar** nas melhores condições |
| B | 3% a 6% | 533 a 575 | 38,8% | 5,9% | **Aprovar** |
| C | 6% a 10% | 501 a 533 | 22,8% | 10,2% | **Aprovar** |
| D | 10% a 19,5% | 456 a 501 | 18,4% | 14,0% | **Aprovar com ajuste** |
| E | > 19,5% | < 456 | 4,8% | 25,9% | **Recusar** |

Como ler:
- **A, B e C (77% dos pedidos):** o lucro esperado é bom. Aprova-se nas condições normais.
- **D (18%):** ainda dá lucro, mas pequeno: cerca de 1 em cada 7 não paga. O banco aprova, mas com **condições que paguem o risco**: juros maiores (o spread do passo 6), valor menor ou entrada.
- **E (5%):** em média dá prejuízo, já que 1 em cada 4 não paga. Recusa-se.

![Faixas](figures/05_faixas_teste.png)

### 7.6 Passo 6: quanto cobrar a mais na faixa D (spread de risco)
O **spread mínimo de risco** é a taxa extra que faz os bons pagadores cobrirem a perda dos maus: spread = PD × perda ÷ (1 − PD).

Exemplo com a PD média da faixa D (12,75%) e 100 clientes de R$ 100 mil:
- cerca de 12,75 não pagam → perda de 12,75 × R$ 45 mil = **R$ 574 mil**;
- os 87,25 que pagam precisam cobrir esse valor: R$ 574 mil ÷ 87,25 = R$ 6,6 mil cada, ou **6,6% do valor**.

Esse número aparece para cada cliente na coluna `spread_risco_min` do arquivo da submissão. Ele dá à mesa de crédito uma base objetiva para precificar.

| Faixa | A | B | C | D | E |
|---|---|---|---|---|---|
| Spread mínimo (PD média da faixa) | 1,2% | 2,0% | 3,9% | 6,6% | 15,0% |

### 7.7 O resultado: o que muda para o banco
Simulação no **teste** (contratos de mai a dez/2023, que o modelo não viu), em uma conta de 1.000 pedidos:

| | Aprovar todos | **Com a política** |
|---|---|---|
| Pedidos aprovados | 1.000 | **952** |
| Maus pagadores na carteira | 88 | **75** |
| Inadimplência da carteira | 8,8% | **7,9%** (−10%) |
| Pedidos recusados | 0 | 48, dos quais 12 seriam maus (26%) e 36 bons |
| Lucro | base (R$ 203,1 mi no teste) | **+2,7%** (R$ 208,6 mi) |

A política barra **14% dos maus pagadores** e perde só **4% dos bons**.

### 7.8 E se o banco quiser reduzir mais a inadimplência?
O corte de 19,5% é o de **maior lucro**. Se o comitê priorizar reduzir a inadimplência, pode apertar o corte, sabendo o custo (resultados no teste):

| Corte (PD) | Aprovação | Inadimplência dos aprovados | Maus barrados | Bons perdidos | Lucro vs aprovar todos |
|---|---|---|---|---|---|
| 10,5% | 79,5% | 6,7% | 39,7% | 18,6% | −2,9% |
| 12,5% | 87,5% | 7,3% | 27,8% | 11,0% | +0,7% |
| **15%** | **91,8%** | **7,6%** | **21,0%** | **6,9%** | **+2,6%** |
| **19,5% (maior lucro)** | **95,2%** | **7,9%** | **14,1%** | **3,9%** | **+2,7%** |
| 25% | 97,9% | 8,4% | 6,2% | 1,7% | +0,2% |

**Um meio-termo atraente é o corte de 15%:** o lucro fica quase igual (+2,6% contra +2,7%), a inadimplência cai mais (7,6% contra 7,9%) e o banco barra 21% dos maus, em vez de 14%. O custo é aprovar 3,4 pontos a menos. Abaixo de ~12% de corte, o lucro fica negativo.

### 7.9 E se as premissas de ganho e perda mudarem?
O corte acompanha as premissas, **sem precisar retreinar o modelo**: basta recalcular a curva de lucro. Corte de maior lucro na validação para outras premissas:

| Perda se não paga (LGD) ↓ / Ganho se paga → | 5% | 10% | 15% |
|---|---|---|---|
| 35% | 16% | 20% | 26% |
| **45% (atual)** | 10,5% | **19,5%** | 20% |
| 60% | 10,5% | 16% | 20% |

Quanto maior o ganho e menor a perda, mais frouxo pode ser o corte. Com ganho alto, o corte para em ~20% a 26%, porque há poucos clientes com PD acima disso.

### 7.10 Aplicação na `base_submissao`
O arquivo [`previsoes_submissao.csv`](previsoes_submissao.csv) tem uma linha por cliente com `pd`, `score`, `faixa`, `decisao`, `spread_risco_min` e os **3 motivos** que mais aumentaram o risco (contribuições SHAP). Os motivos permitem explicar a decisão ao cliente e atendem ao direito de revisão de decisões automatizadas (LGPD, art. 20).

| Decisão | % dos 50.000 pedidos |
|---|---|
| Aprovar (faixas A, B, C) | 76,9% |
| Aprovar com ajuste (faixa D) | 16,2% |
| Recusar (faixa E) | 6,9% |

A submissão tem mais recusas que o teste (6,9% contra 4,8%) porque os pedidos atuais são maiores e mais longos (seção 6.3).

---

## 8. Como colocar em produção

1. **Escoragem em tempo real:** o pedido chega, as features são calculadas com `src/features.py` (a mesma função do treino) e o modelo devolve PD, score, faixa, decisão e motivos em milissegundos.
2. **Monitoramento mensal:** PSI da PD e das principais variáveis (alerta acima de 0,10, ação acima de 0,25), taxa de aprovação por faixa e inadimplência observada por safra.
3. **Recalibração** de a e b assim que houver desempenho dos novos contratos (60 dias após o vencimento das primeiras parcelas, para sinais precoces).
4. **Retreino** anual ou quando o PSI passar de 0,25, sempre incluindo os contratos mais recentes que já amadureceram.
5. **Grupo de controle:** aprovar uma pequena amostra aleatória da faixa E para medir o desempenho dos recusados e corrigir o viés de seleção. Isso é o que permite, com o tempo, aprender sobre os pedidos grandes e longos que hoje quase só aparecem entre os recusados.

---

## 9. Limitações (e próximos passos)

| Limitação | Próximo passo |
|---|---|
| Sem dados de bureau | Integrar Serasa/SPC/SCR: é o maior ganho esperado de poder preditivo e o caminho para as metas de Gini e KS |
| Cadastro é uma foto atual | Guardar o cadastro de cada data de pedido |
| Treino só com aprovados (viés de seleção); a submissão parece mais com os recusados | Grupo de controle e inferência de rejeitados |
| O alvo só vê parcelas registradas; 6,7% dos aprovados não têm parcelas | Integrar o status de cobrança/baixa do contrato |
| Ganho e LGD são premissas fixas | Validar com finanças; LGD por produto |
| Pedidos atuais diferentes do histórico (PSI da PD 0,107; PSI de crédito ÷ renda 3,5 e de prazo 1,8) | Monitorar e recalibrar com as primeiras safras |
| O teste foi lido duas vezes: uma no modelo original e outra no modelo final, com a configuração decidida antes, na validação | A prova limpa é a safra de 2024, quando amadurecer |

---

## 10. Perguntas prováveis da banca

**Por que LightGBM e não regressão logística?** O LightGBM captura relações não lineares e interações (por exemplo, prazo longo pesa mais para quem não tem histórico), lida com nulos sem imputação e continua explicável via SHAP, com motivos por cliente. Foi a escolha definida para o projeto.

**Uma AUC de 0,69 é boa?** É moderada. Em concessão com bureau, o mercado costuma ver de 0,70 a 0,80. Sem bureau e com cadastro desatualizado, 0,69 é coerente, e a política ainda gera lucro e reduz a inadimplência. Mais importante que a AUC isolada: as faixas são monotônicas (de 2% a 26%) e a PD é calibrável.

**Por que não bateram as metas no teste?** Na validação bateram. No teste, o período é mais difícil, e tudo o que foi tentado com os dados disponíveis parou em Gini 0,37 (seção 6.5). O próximo ganho exige informação nova, principalmente bureau.

**Como garantiram que não houve vazamento de dados?** (1) Features point-in-time, com teste automatizado. (2) Split por data: o teste é o futuro. (3) Folds agrupados por cliente. (4) Todas as escolhas de modelagem foram feitas com a CV e a validação; o teste foi usado só para medir.

**Por que a calibração no teste não ficou perfeita?** Ela foi ajustada na validação, um período com menos inadimplência (7,6%) que o teste (8,8%). É o comportamento esperado de crédito ao longo do tempo, e por isso o plano de produção prevê recalibração periódica.

**Por que tirar o sexo?** Discriminação por gênero não é aceitável em concessão. Mostramos também que o modelo sem a variável tem desempenho parecido nos dois grupos.

**Por que tirar o valor do crédito e o valor do bem?** Sozinhos, eles não separam bons de maus (AUC 0,52), tirá-los não muda a AUC, e são as variáveis que mais mudaram entre o histórico e os pedidos atuais. O prazo e as razões de comprometimento, que têm sinal, continuam no modelo.

**O que é o "aprovar com ajuste"?** Clientes com PD entre 10% e 19,5% ainda dão lucro, mas a margem é pequena. O banco aprova com preço que cubra o risco (spread mínimo calculado por cliente), valor menor ou entrada.

---

## Apêndice A: como funciona cada métrica

Notação: *y* = 1 para mau pagador e 0 para bom; *p* = PD prevista pelo modelo; *n* = número de contratos. As funções estão em `src/metrics.py`, exceto as de política, que estão em `src/scorecard.py` e `src/politica.py`.

### A.1 Discriminação: o modelo separa bons de maus?

**AUC (área sob a curva ROC).**
- *Como funciona:* ordene os contratos da maior PD para a menor. Para cada ponto de corte, conte a fração de maus acima do corte (taxa de verdadeiros positivos, TPR) e a fração de bons acima do corte (taxa de falsos positivos, FPR). A curva ROC liga esses pontos, e a AUC é a área sob ela.
- *Leitura equivalente:* sorteie um mau e um bom ao acaso. A AUC é a probabilidade de o mau ter recebido a PD maior.
- *Escala:* 0,5 é um sorteio e 1,0 é a separação perfeita. Em crédito de concessão com bureau, o comum é de 0,70 a 0,80.
- *No projeto:* 0,686 no teste, ou seja, em 69% dos pares o mau recebeu PD maior que o bom.
- *Cuidado:* a AUC só olha a **ordem**. Multiplicar todas as PDs por 2 não muda a AUC, por isso ela não diz se a PD está na escala certa (isso é a calibração, A.2).

**Gini.**
- *Fórmula:* Gini = 2 · AUC − 1.
- *Por que existe:* é a mesma informação da AUC, numa escala de 0 (aleatório) a 1 (perfeito). É a forma tradicional de reportar em bancos.
- *No projeto:* 2 · 0,686 − 1 = 0,371.

**KS (Kolmogorov-Smirnov).**
- *Como funciona:* para cada valor de score, calcule a fração acumulada de maus e a de bons até ali. O KS é a **maior distância vertical** entre essas duas curvas, o que equivale a max(TPR − FPR) na curva ROC.
- *Leitura:* em algum ponto de corte, o modelo já pegou 27,6 pontos percentuais a mais de maus do que de bons (teste).
- *Escala:* de 0 (curvas iguais) a 1. Em crédito, 0,20 a 0,30 é aceitável e acima de 0,30 é bom.
- *Diferença para a AUC:* o KS olha **um único** ponto, o de maior separação; a AUC resume todos.

**PR-AUC (área sob a curva precisão × recall).**
- *Como funciona:* para cada corte, a *precisão* é a fração de maus entre os contratos acima do corte, e o *recall* é a fração de todos os maus que ficaram acima do corte. A PR-AUC é a precisão média ao longo do recall (`average_precision_score`).
- *Referência:* um modelo aleatório tem PR-AUC igual à taxa de maus. No teste, a referência é 0,088 e o modelo tem 0,173, quase o dobro.
- *Por que usar:* com só 8,8% de maus, a AUC pode parecer boa mesmo com muitos falsos alarmes. A PR-AUC mostra quanto a lista dos "mais arriscados" é de fato formada por maus.

### A.2 Calibração: a PD tem a escala certa?

**Brier score.**
- *Fórmula:* Brier = (1/n) · Σ (p − y)², o erro quadrático médio entre a PD e o que aconteceu.
- *Escala:* 0 é perfeito. A referência é prever a taxa de maus para todos: com taxa de 8,8%, o Brier dessa previsão constante é 0,088 · 0,912 ≈ 0,080. O modelo tem 0,077 no teste. É só um pouco melhor porque o Brier mistura ordenação e escala, e com eventos raros ele varia pouco.
- *Por que usar:* ao contrário da AUC, o Brier piora se a PD estiver na escala errada. Por isso ele mostra se a calibração ajudou.

**PD média × taxa de maus observada.**
- *Como funciona:* compara a média das PDs com a fração real de maus no mesmo conjunto. Se a calibração estiver certa, as duas batem.
- *No projeto:* 7,4% prevista contra 8,8% observada no teste (o modelo subestima o risco em ~16%).

**Curva de calibração por decil** (figura `04_roc_calibracao.png`, à direita).
- *Como funciona:* divida os contratos em 10 grupos pela PD. Em cada grupo, marque a PD média (eixo x) e a taxa de maus observada (eixo y). Pontos sobre a diagonal = calibração perfeita; pontos acima da diagonal = o modelo subestima o risco.

**Calibração de Platt.**
- *Como funciona:* ajusta uma regressão logística de uma variável sobre o log-odds bruto do LightGBM: PD = 1 / (1 + e^−(a·s + b)). O ajuste usa as previsões fora da amostra da validação.
- *Propriedade:* a função é crescente, então a ordem dos clientes não muda (AUC, Gini e KS ficam iguais); só a escala da PD é corrigida.

### A.3 Estabilidade: a população mudou?

**PSI (Population Stability Index).**
- *Como funciona:* divida a variável em 10 faixas pelos decis da população de referência, de modo que cada faixa tenha 10% dela. Conte a fração da população nova em cada faixa. Então PSI = Σ (atual − esperado) · ln(atual ÷ esperado).
- *Escala usual:* < 0,10 estável; 0,10 a 0,25 atenção; > 0,25 mudança relevante.
- *Exemplo:* se uma faixa tinha 10% da referência e passa a ter 30% da população nova, só ela soma (0,30 − 0,10) · ln(3) = 0,22.
- *Detalhe de implementação:* valores nulos ficam fora do cálculo. Uma mudança na fração de clientes **sem histórico** (variáveis nulas) não aparece no PSI dessas variáveis; ela aparece nas contagens, que são preenchidas com zero.

### A.4 Explicabilidade

**SHAP (contribuições do LightGBM).**
- *Como funciona:* para cada cliente, o log-odds previsto é decomposto numa soma: valor médio do modelo + uma contribuição por variável. A contribuição é o efeito médio da variável considerando todas as ordens possíveis de entrada das variáveis (valor de Shapley, da teoria dos jogos). O LightGBM calcula isso de forma exata para árvores (`pred_contrib=True`).
- *Global:* a média do valor absoluto das contribuições mostra quais variáveis mais mexem na PD (figura `04_shap_global.png`).
- *Por cliente:* as 3 maiores contribuições positivas viram os motivos da decisão em `previsoes_submissao.csv`.

### A.5 Equidade

**Métricas por grupo (sexo).** São as mesmas métricas acima (AUC, PD média, taxa de maus), calculadas separadamente para cada grupo. Neste sentido, o modelo é justo se ordena igualmente bem os dois grupos (AUC parecida) e se a PD média de cada grupo fica perto da inadimplência real dele, sem penalizar um grupo com PD inflada.

### A.6 Métricas da política

| Métrica | Fórmula | Leitura |
|---|---|---|
| Taxa de aprovação | aprovados ÷ total | Quanto do volume o banco mantém |
| Inadimplência dos aprovados | maus aprovados ÷ aprovados | A inadimplência da carteira que vai existir |
| Maus barrados | maus recusados ÷ total de maus | Quanto do problema a política evita |
| Bons perdidos | bons recusados ÷ total de bons | O custo comercial da política |
| Lucro | Σ ganho · valor (bons aprovados) − Σ LGD · valor (maus aprovados) | Resultado em R$ com as premissas de ganho (10%) e LGD (45%) |
| Lucro vs aprovar todos | (lucro da política − lucro de aprovar todos) ÷ lucro de aprovar todos | Quanto a política acrescenta ao resultado |
| Ponto de equilíbrio | PD* = ganho ÷ (ganho + LGD) | Acima dessa PD, a perda esperada supera o ganho esperado: 0,10 ÷ 0,55 = 18,2% |
| Spread mínimo de risco | PD · LGD ÷ (1 − PD) | Taxa extra (em % do valor) que, cobrada dos bons, paga a perda esperada dos maus |
| Score | 600 + 57,7 · ln(odds bom:mau ÷ 50) | Escala de pontos: 600 = odds 50:1, e cada +40 pontos dobra as odds |

---

## Reprodução
Os comandos estão no [`README.md`](../README.md). Os números deste relatório vêm de `reports/01_qualidade_dados.json`, `03_modelagem.json`, `04_avaliacao.json` e `05_politica.json`. Os testes das seções 6.3 e 6.5 que não estão no notebook 03 foram feitos com as mesmas funções de `src/train.py` (`cv_auc`) e estão resumidos aqui.
