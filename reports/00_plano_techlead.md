# Plano do projeto (visão de tech lead)

Este plano foi escrito **antes** de qualquer modelagem. Ele fixa o problema, as métricas e as regras do jogo, para que o modelo não seja ajustado ao resultado.

## 1. O problema de negócio

O banco quer **reduzir a inadimplência** de empréstimos pessoa física e ainda não tem uma estratégia para usar um modelo. A entrega são duas peças:

1. **Modelo de PD** (probabilidade de inadimplência) por contrato solicitado, que roda em tempo real com os dados disponíveis no momento do pedido.
2. **Política de crédito** que transforma a PD em decisão: aprovar, aprovar com ajuste de condições ou recusar.

A pergunta que o banco quer responder é: *"dado este pedido, quanto risco eu corro e o que devo fazer?"*. Por isso a PD precisa ser **calibrada** (uma PD de 10% tem que significar cerca de 10 maus em cada 100), e não apenas ordenar bem.

## 2. Unidade de análise e o que o modelo pode ver

| Item | Decisão |
|---|---|
| Linha de treino | 1 contrato **aprovado** do histórico (`historico_emprestimos`) |
| Linha de escoragem | 1 contrato da `base_submissao` (o pedido mais recente de cada cliente) |
| Dados do contrato | Apenas o que a submissão também tem: tipo, valor do crédito, valor do bem, parcela, dia e hora do pedido |
| Dados do cliente | Cadastro (`base_cadastral`) |
| Histórico do cliente | Somente o que aconteceu **antes da data do pedido** (pedidos anteriores e parcelas já pagas) |

Regra de ouro (*point-in-time*): uma variável só entra se estaria disponível no instante da decisão. Usar parcelas pagas depois do pedido seria vazamento de informação: o modelo pareceria ótimo no teste e falharia em produção.

`sexo` fica **fora** do modelo por decisão de política (risco de discriminação, LGPD art. 20 e boas práticas de crédito responsável). A variável é usada só na auditoria de equidade.

## 3. Definição de inadimplência (variável alvo)

O banco deixou a definição em aberto. Comparamos as opções nos contratos com janela de observação completa:

| Definição (pior atraso em parcelas que vencem nos 12 primeiros meses) | Taxa de maus |
|---|---|
| 30+ dias | 15,1% |
| **60+ dias** | **8,7%** |
| 90+ dias | 4,6% |

**Escolha: mau = atraso de 60 dias ou mais em alguma parcela que vence nos 12 primeiros meses do contrato** (*ever 60+ MOB 12*).

Por quê:
- **30+ é ruidoso**: 42% dos clientes que chegam a 30 dias de atraso não chegam a 60. Boa parte é atraso operacional (esqueceu o boleto, salário atrasou), não perda.
- **90+ (padrão de Basileia)** tem poucos eventos e exige mais tempo de maturação, o que tiraria do treino os contratos mais recentes.
- **60+** fica no meio: pega quem tende a não pagar, com volume de eventos suficiente para treinar.
- **12 meses** cobre o prazo típico dos contratos (mediana de 12 parcelas) e é a janela usual de modelos de concessão.

Só entram no treino contratos **maduros**: a janela de 12 meses mais 60 dias precisa ter terminado antes do fim dos dados (22/02/2025). Contratos sem nenhuma parcela registrada ficam de fora, porque não há como observar o comportamento deles.

## 4. Estratégia de validação

O modelo vai escorar pedidos **futuros**, então a validação também é temporal (*out-of-time*):

| Conjunto | Período (ordem da data de decisão) | Uso |
|---|---|---|
| Treino | 70% mais antigos | Ajuste de hiperparâmetros com validação cruzada de 5 folds agrupada por cliente |
| Validação | 15% seguintes | Calibração da PD e escolha do ponto de corte da política |
| Teste | 15% mais recentes | **Uma única** avaliação final; nenhum ajuste depois dela |

Os folds são agrupados por cliente para que contratos do mesmo cliente não fiquem dos dois lados de um fold.

## 5. Métricas e critérios de aceite

| Métrica | O que mede | Por que importa | Meta |
|---|---|---|---|
| **AUC / Gini** | Capacidade de ordenar bons e maus | Métrica padrão do mercado; Gini = 2·AUC − 1 | Gini ≥ 0,40 no teste |
| **KS** | Maior separação entre as distribuições de bons e maus | Comum em bancos brasileiros | KS ≥ 0,30 |
| **Brier / calibração** | Se a PD prevista bate com a taxa observada | A política usa a PD como número, não só como ordem | Curva de calibração próxima da diagonal |
| **Taxa de maus por faixa** | Monotonicidade do score | Faixas piores precisam ter mais inadimplência | Crescente de A para E |
| **PSI** | Estabilidade da população (teste × submissão) | Monitoramento em produção | PSI < 0,10 estável; 0,10–0,25 atenção; > 0,25 recalibrar |
| **Lucro simulado** | Resultado financeiro da política | É o que o banco quer melhorar | Maior que aprovar todos |

AUC sozinha não basta: um modelo com AUC alta e PD descalibrada leva a cortes errados. Por isso a avaliação combina ordenação, calibração e resultado financeiro.

## 6. Modelo

- **Algoritmo: LightGBM** (decisão do projeto). Lida bem com nulos e com relações não lineares, é rápido para escorar em tempo real e permite explicar cada decisão (contribuições SHAP nativas via `pred_contrib`).
- **Hiperparâmetros**: Optuna, maximizando a AUC média da validação cruzada no treino.
- **Ablação**: o mesmo LightGBM só com cadastro + contrato, para medir quanto o histórico de pagamentos agrega.
- **Calibração**: Platt (regressão logística sobre o log-odds do modelo), ajustada na validação, que é mais recente que o treino e já absorve parte da mudança de taxa de maus no tempo. Como o modelo final é retreinado com treino + validação, a calibração usa as previsões fora da amostra (5 folds agrupados por cliente) da validação.

## 7. Política de crédito (esboço, fechado na etapa 5)

1. **Score 0–1000** a partir da PD calibrada (escala de mercado: mais pontos = menos risco).
2. **Faixas A–E** com PD crescente, para a área de crédito operar sem olhar decimais.
3. **Ponto de corte** escolhido na validação pelo **lucro esperado**: ganho em quem paga menos perda em quem não paga.
   - Premissas (parâmetros em `src/config.py`): ganho de 10% do valor liberado por contrato bom; perda de 45% do valor liberado por contrato mau (LGD de Basileia para crédito sem garantia).
   - Equilíbrio teórico: aprovar enquanto PD < ganho / (ganho + LGD) = 18,2%.
4. **Três decisões**:
   - **Aprovar** (faixas A–C): risco baixo, condições padrão.
   - **Aprovar com ajuste** (faixa D): risco aceitável só com preço ou exposição ajustados. A política informa o **spread mínimo de risco**, PD·LGD / (1 − PD), e sugere reduzir o valor ou pedir entrada.
   - **Recusar** (faixa E): PD acima do corte.
5. **Motivos da decisão**: as três variáveis que mais aumentaram o risco de cada cliente (exigência de explicabilidade e de revisão de decisão automatizada).

## 8. Tratamento de dados (antes de qualquer feature)

As bases têm sujeira injetada de propósito, e ela é tratada antes de qualquer transformação:
- IDs duplicados (cópias com valores perturbados): fica o primeiro registro.
- Categorias com grafias diferentes (`MASCULINO`, `Feminino `, `nao`, `Credito rotativo`): padronizadas; "Não informado" vira nulo.
- Renda em texto (`R$ 90.000,00`, negativa, `não informado`, valores fora de escala): convertida e validada.
- Datas inválidas (`31/02/1990`, `2025-13-01`, nascimento em 1901 ou no futuro) e horas inválidas (`-1`, `25`): viram nulo.
- Valor do crédito com erro de escala (exatamente 100× o valor do bem): dividido por 100.
- Parcelas duplicadas: removidas.

Cada correção é contada e registrada em `reports/01_qualidade_dados.json`.

## 9. Entregáveis

| Etapa | Código | Notebook | Saída |
|---|---|---|---|
| 1. Exploração e tratamento | `src/clean.py` | `01_exploracao.ipynb` | Bases limpas e relatório de qualidade |
| 2. Separação | `src/target.py`, `src/features.py`, `src/split.py` | `02_separacao.ipynb` | Alvo, features e split OOT |
| 3. Modelagem | `src/train.py` | `03_modelagem.ipynb` | LightGBM ajustado e ablação |
| 4. Avaliação | `src/evaluation.py` | `04_avaliacao.ipynb` | Métricas no teste, calibração e estabilidade |
| 5. Política | `src/politica.py` | `05_politica.ipynb` | Corte, faixas e decisões da submissão |

## 10. Riscos conhecidos

- O cadastro é uma foto atual: renda e ocupação de contratos antigos podem ter mudado.
- O alvo só enxerga atraso em parcelas **pagas** com atraso. Quem nunca pagou e não tem registro de parcela fica fora do treino (reject inference e casos sem parcelas ficam como limitação).
- Pedidos recusados no passado não têm desempenho: o modelo aprende só com aprovados (viés de seleção).
- Os parâmetros financeiros (ganho e LGD) são premissas e devem ser validados com a área de finanças.
