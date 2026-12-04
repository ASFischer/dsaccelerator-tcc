# Decisões e limitações

Registro das decisões do projeto, em ordem de etapa. Cada item diz o que foi decidido, por quê e quem validou.

## Etapa 1 — Qualidade e EDA (nb01, `src/data_loader.py`)

| # | Decisão | Evidência | Validada |
|---|---|---|---|
| 1.1 | Cadastral e submissão: manter a **1ª ocorrência** de cada `id_cliente` | 600 (cadastral) e 400 (submissão) clientes duplicados; a cópia fica no fim do arquivo e tem valores alterados (renda, hora, valor do crédito) | Sim |
| 1.2 | Categorias: tirar espaços, uniformizar caixa e acento, mapear para a forma mais frequente | `sexo` 6→3 categorias, `dia_semana` 10→7, `tipo_contrato` 6→3 | Sim |
| 1.3 | `renda_anual` para número; "não informado" e **renda negativa → nulo** | 4 formatos de texto ("R$ …", sem milhar, etc.), 101 "não informado" e ~67 valores negativos (−2 mil a −50 mil) que não parecem sinal trocado | Sim |
| 1.4 | `data_solicitacao` fora do padrão → **nulo** | Todas as 51 são "2025-13-01" e todas as 50 são "24/02/2025", com dias da semana variados: são valores constantes, não datas recuperáveis. A coluna não é feature | Sim |
| 1.5 | Parcelas: remover só as **linhas idênticas em todas as colunas** (4.976) | Nesses casos a soma bruta dos pagamentos bate com o previsto em 1,3% das parcelas; sem as repetições, em 94,7% | Sim |
| 1.6 | `versao_parcela` **não é renegociação**: é o fracionamento da parcela | Vencimento igual entre versões em 99,7% dos casos; soma dos previstos ≈ pago em 98%; o valor pago aparece repetido em cada versão | Sim |
| 1.7 | Consolidação da parcela (no `features.py`): **previsto = soma dos previstos das versões**; **pago = valor pago de uma versão só**, somando pagamentos parciais dentro da versão; **vencimento = `data_prevista_pagamento`** | Itens 1.5 e 1.6 | Sim |
| 1.8 | Data de observação = **22/02/2025** | É o máximo de `data_real_pagamento` e de vencimento; o arquivo não tem parcelas futuras | Sim |
| 1.9 | Outliers (renda máx. 117 mi; `valor_credito` da submissão máx. 135 mi) **sem tratamento no loader**; decisão no modelo | Máx./p99 = 217× (renda) e 72× (crédito, submissão) | Sim |

### 1.10 Valores do contrato na submissão fora da distribuição do treino
- **Problema:** PSI treino × submissão de `valor_bem` 2,46, `valor_credito` 1,96 e `valor_parcela` 0,95; as demais variáveis têm PSI < 0,05. Mediana de `valor_credito`: 450 mil na submissão, 97 mil no treino e 101 mil nos aprovados de 2025. As razões (crédito/bem, parcela/crédito, crédito/renda) também têm PSI de 0,6 a 2,1, então não é só escala.
- **Diagnóstico (nb01, seção 4.2):** os contratos da submissão não estão no histórico; em relação aos aprovados do próprio cliente o valor é ~4× maior, mas muito disperso (P25 1,9 / P75 8,5). Recusados têm valor mediano maior que aprovados, então parte da diferença pode ser seleção (solicitações × aprovados).
- **Decisão (validada):** manter os valores como feature, mas como **percentil dentro do período**, e comparar três candidatos no nb03:
  - **A:** sem valores (referência segura);
  - **B:** percentil do valor dentro do mês da decisão, calculado **somente entre contratos aprovados**; na submissão, percentil dentro da própria submissão;
  - **C:** valor bruto (só referência, para medir a degradação).
- **Critério de adoção do B** (definido antes dos resultados): (1) supera o A na validação e no teste fora do tempo com ganho maior que o IC 95% do bootstrap; (2) PSI do score na submissão < 0,25; (3) Spearman entre os scores de B e A na submissão ≥ 0,8. Se algum falhar, o modelo final é o A e o ganho possível do B vira limitação.
- **Risco residual:** supõe-se que a posição relativa do contrato carrega o mesmo risco hoje e no passado; os critérios 2 e 3 detectam sintomas dessa falha, mas não a provam.
- **Exceção ao plano:** o percentil é uma feature derivada (o plano dizia "sem features derivadas"); só entra no modelo final se o B for adotado.

## Etapa 2 — Target e features (nb02, `src/features.py`)

| # | Decisão | Evidência | Validada |
|---|---|---|---|
| 2.1 | *(substituído pela etapa 7)* Target = alguma das **6 primeiras parcelas** com DPD > 5 dias (principal) e > 30 (comparação); só contratos aprovados e **maduros** (6ª parcela venceu há mais de X dias) | Regra do plano; 98.861 contratos maduros, 22,5% de inadimplência (DPD > 5) e 9,4% (DPD > 30); todo DPD > 30 é também DPD > 5 | Sim (plano) |
| 2.2 | DPD da parcela quitada = data de conclusão − vencimento; não quitada = observação (22/02/2025) − vencimento; quitada se pago ≥ previsto − R$ 0,01 | Consolidação do item 1.7; 99,75% das parcelas quitadas | Sim (plano) |
| 2.3 | *(substituído pela etapa 7)* Janela fixa de 6 parcelas (*performance window*) | Maturidade, exposição comparável, proximidade da decisão e ambiguidade das parcelas ausentes | Sim (plano) |
| 2.4 | Percentil dos valores (modelo B) calculado **só entre os aprovados do mesmo mês**, antes de filtrar os maduros | Item 1.10 | Sim |
| 2.5 | Idade = anos entre `data_nascimento` e a **data da decisão** (treino) ou da solicitação (submissão; nula → data de observação) | Evita usar informação posterior ao pedido | Sim |
| 2.6 | *(substituído pela etapa 7)* Separação fora do tempo pela data de decisão: **treino até 31/12/2022 (62.580), validação 2023 (22.255), teste 2024 em diante (14.026)** | Mantém validação e teste parecidos (taxa 17,6% e 17,5%) e treino longo | Sim |
| 2.7 | *(substituído pela etapa 7)* Sem `scale_pos_weight` para DPD > 5 (≥ 20%); comparar pesos no nb03 para DPD > 30 | Regra de decisão do plano: 25,3% no treino | Sim (plano) |
| 2.8 | *(`sexo` saiu na etapa 8; a seleção por IV continua)* **Seleção de variáveis:** LightGBM e XGBoost usam todas as candidatas; só o baseline logístico usa o conjunto reduzido (remove as 9 variáveis com IV < 0,02, mantendo `sexo` por decisão do usuário) | 10 variáveis com IV < 0,02 (`renda_anual`, `tipo_moradia`, `nivel_educacao`, `estado_civil`, `sexo`, `dia_semana_solicitacao`, `possui_imovel`, `hora`, `tipo_contrato`, `possui_carro`); PSI > 0,25 só nos valores brutos (modelo C, só referência); nenhum VIF > 10 | Sim |
| 2.9 | A separação por data **exige `data_decisao` preenchida** (erro se faltar) | Deixar a data nula cair no teste (comportamento anterior: o contrato entrava no teste sem idade nem safra). Hoje há 0 casos; a regra protege atualizações futuras da base | Sim |

### Limitações do target (target antigo; as atuais estão na etapa 7)
- **Maturidade e seleção:** 24 mil aprovados (≈ 20% dos que têm parcelas) ficam sem target: 20.450 com 6 ou mais parcelas planejadas mas menos de 6 vencidas (parcelas ausentes: quitação antecipada ou inadimplência?) e 3.528 com menos de 6 parcelas planejadas. A mistura de `tipo_contrato` não muda (38% / 37% / 25%), mas o efeito sobre o risco é desconhecido.
- **Deriva do target:** taxa de 25,3% no treino contra 17,5% no teste; probabilidades precisam de calibração na validação.
- **Safras recentes:** só entram contratos cuja 6ª parcela já venceu, o que pode enviesar 2024 e 2025.

## Etapa 3 — Modelagem (nb03, `src/train.py`)

Cada decisão registra o que foi sugerido, as alternativas e por que uma foi escolhida no lugar das outras.

| # | Decisão | Alternativas consideradas | Por que esta | Evidência | Validada |
|---|---|---|---|---|---|
| 3.1 | Tuning Optuna (TPE, 25 tentativas, CV 5 dobras agrupado por cliente, PR-AUC); nº de árvores vem do CV | Grade fixa; tunar na validação; mais tentativas | Validação fica intacta para escolher limiar e comparar; PR-AUC é adequada a classe minoritária. Mais tentativas = custo maior, ganho esperado de centésimos de AUC | Seção 1 | Sim |
| 3.2 | **LightGBM** como algoritmo | XGBoost; logística | LightGBM e XGBoost empatam (DeLong p=0,44/0,89; ΔAUC IC [−0,002; 0,004]; Spearman 0,95); regra pré-definida: empate → mais rápido (3,2 s vs 6,9 s). Logística fica ~0,09 de AUC abaixo | Seção 3 | Sim |
| 3.3 | **Conjunto final = A** (sem valores do contrato) | **B** (percentil dos valores no mês, sugerido por mim e que o usuário achou bom); **C** (valores brutos) | B falhou o critério 1 pré-registrado na validação (ΔAUC IC [−0,0001; 0,010]; ΔF1 IC [−0,013; 0,002]). No teste B ganha +0,009 de AUC (IC [0,003; 0,015]) mas sem ganho de F1. Critérios 2 (PSI 0,066) e 3 (Spearman 0,86) passaram. Ganho pequeno não compensa o risco de a escala dos valores mudar na submissão (PSI até 2,46 nos valores brutos). C só como referência (PSI do score 0,15, AUC 0,708) | Seção 4 | Sim (usuário aceitou o A) |
| 3.4 | *(substituído pela etapa 7)* DPD > 30 sem peso de classe | `n_neg/n_pos` (9,35); `√(n_neg/n_pos)` | PR-AUC praticamente igual (0,182 / 0,184 / 0,183); pesos distorcem probabilidades (Brier 0,074 vs 0,176) e o nb04 precisa delas calibradas | Seção 5 | Sim |
| 3.5 | *(substituído pela etapa 8: DeLong removido)* DeLong devolve z = 0 e p = 1 quando os dois scores são idênticos | Deixar o resultado NaN (divisão 0/0) | Comparar um modelo com ele mesmo não é erro, é "sem diferença"; `tests/test_evaluate.py` confere o DeLong com o AUC do scikit-learn | Seção 3 | Sim |

*(substituído: target antigo, ver etapas 7/8)* Referência: AUC ≈ 0,70 (A: 0,699/0,694); logística ≈ 0,61. Poder preditivo modesto (F1 ≈ 0,48): a política deve usar calibração e faixas de risco.

## Etapa 4 — Avaliação e política (nb04, `src/policy.py`)

| # | Decisão | Alternativas consideradas | Por que esta | Evidência | Validada |
|---|---|---|---|---|---|
| 4.1 | *(substituído: target antigo, ver etapas 7/8)* Calibração **isotônica** ajustada na validação, escolhida por validação cruzada dentro da validação (o teste só confirma), com desempate pelo score bruto (1e-6) | Sem calibração; Platt | Score bruto superestima (média 0,22 vs 0,175 real). Brier no teste: isotônica 0,1181 < Platt 0,1208 < bruto 0,1236; ECE 0,010 / 0,035 / 0,060. A isotônica pura cria degraus que travam cortes (faixa C ficou vazia), por isso o desempate | Seção 1 | Sim |
| 4.2 | *(substituído: target antigo, ver etapas 7/8)* p₁ = **0,118**: maior corte com recall de "não aprovar direto" ≥ 80% (valid) | Recall-alvo maior ou menor; corte de máximo F1 único | Foco em recall pedido (política segura) sem barrar todos: 33% aprovados direto. Teste: recall 78,9%, dentro do IC | Seção 4 | Sim |
| 4.3 | *(substituído: target antigo, ver etapas 7/8)* p₂ = **0,250**: máximo F1 acima de p₁ | Rejeitar a partir de p₁; p₂ mais alto | Rejeitar só onde a inadimplência é 62%; 11% rejeitados, precision 62% (valid) / 62% (teste) | Seção 4 | Sim |
| 4.4 | *(substituído: target antigo, ver etapas 7/8)* **Decisão em 3 classes** (aprovar, ajuste, rejeitar) por p₁ e p₂; faixas A–E só como visão de gestão (A/B e C/D dividem as zonas na mediana do volume) | Manter A–E como decisões (plano original); quantis globais; cortes por inadimplência alvo | Faixas monotônicas, mas IC de Wilson sobreposto em A/B, B/C (e C/D no teste): o modelo (AUC 0,70) não distingue A–D; só E se separa. Faixas sem poder estatístico não sustentam decisões. O corte C/D cai no degrau da isotônica em 0,118 (igual a p₁) e separa clientes só pelo desempate do score bruto: C e D não são separáveis | Seção 5 | Sim |
| 4.5 | *(substituído: target antigo, ver etapas 7/8)* EL = PD × LGD × EAD com LGD 45/60/75% e EAD = `valor_credito`; ajuste sem redução de exposição | Reduzir exposição na faixa de ajuste | Efeito do ajuste não é medido; reduz EL em 31% (valid) / 35% (teste) só pela rejeição | Seção 6 | Sim |
| 4.6 | *(substituído: target antigo, ver etapas 7/8)* Alerta da submissão aceito e documentado (sem ajuste ao modelo) | Reajustar o corte para a submissão; ignorar | Nenhuma variável isolada mudou (PSI máx. 0,04); soma de +0,20 log-odds espalhada (renda, organização, ocupação); AUC adversarial 0,61. Não se separa mudança real de perfil de efeito de seleção (treino só com aprovados); mudar corte sem desfecho observado seria arbitrário | Seção 10 | Sim |
| 4.7 | *(substituído: target antigo, ver etapas 7/8)* **Corte único** (p₁ e p₂ do conjunto todo), com o desempenho por clientes já vistos e novos reportado à parte | Escolher p₁ só entre clientes novos; separar o treino por cliente | Não há como confirmar se o produto atende sobretudo clientes novos (65% da submissão já aparece no treino). Escolher só por novos deixaria o corte conservador demais para os demais. No teste: AUC 0,749 (já vistos) e 0,640 (novos); recall de "não aprovar direto" 82% e 76%. Se o foco for clientes novos, refazer p₁ com `outputs/tables/nb04_clientes_vistos_novos.csv` | Seção 7b | Sim |
| 4.8 | Modelo final em `models/modelo_final.joblib` com as versões das bibliotecas dentro (`versoes`) | Salvar só o modelo; reajustar a cada uso | O arquivo é *pickle* (executa código ao abrir e depende da versão das bibliotecas): as versões explicam uma falha de abertura; carregar só arquivos gerados pelo próprio projeto. `tests/test_pipeline.py` confere que reproduz `previsoes.csv` | Seção 11 | Sim |

*(substituído: target antigo, ver etapas 7/8)* **Alerta da submissão:** PSI do score 0,067, mas rejeição de 19,9% contra 11,0% no teste (probabilidade média 0,225 contra 0,175).

**Categoria nova na submissão:** `tipo_renda = 'Empresário'` não existe no treino; `train.preparar` avisa e trata como nulo (o aviso agora aparece no nb04). Quantidade de clientes afetados: ver a saída do nb04.

## Etapa 5 — Revisão e empacotamento (README, testes, `models/`)

| # | Decisão | Alternativas consideradas | Por que esta | Validada |
|---|---|---|---|---|
| 5.1 | `README.md` (entregas, resultados, limitações, como rodar e usar o modelo), `docs/DECISOES.md` e `docs/METRICAS.md`; deck executivo **fora do escopo por ora** | Deck no Slides | Pedido do usuário: o deck não é necessário agora | Sim |
| 5.2 | `openpyxl` fica em `requirements.txt` | Remover | O nb01 lê o dicionário de dados em Excel com `pandas.read_excel` | Sim |
| 5.3 | Testes: target, features, categorias novas, cortes e faixas, calibrador, estatísticas (`evaluate`), data de decisão, previsões e modelo final | Só testar nos notebooks | Os cálculos que decidem modelo e cortes quebram sem aviso; 14 testes | Sim |

## Etapa 6 — Modelo em uso: API, app e Docker (`src/scoring.py`, `api/`, `app/`)

| # | Decisão | Alternativas consideradas | Por que esta | Validada |
|---|---|---|---|---|
| 6.1 | Um só núcleo `src/scoring.py` (`pontuar`, `explicar`), usado pela API, pelo app e pelos testes | Repetir o trecho do README em cada lugar | A regra de pontuação fica num lugar só; o teste compara com `previsoes.csv` (50.000 clientes, idêntico) | Sim |
| 6.2 | API em **FastAPI** | Flask | Valida a entrada pelo tipo (Pydantic) e gera a página `/docs` sozinha, que serve de demonstração na banca | Sim |
| 6.3 | Entrada com os 19 campos tipados e opcionais; `extra="forbid"`; de 1 a 1.000 clientes por chamada | Aceitar qualquer JSON | Tipo errado ou campo com nome errado dá erro 422 em vez de virar nulo sem aviso; o limite evita uma chamada gigante travar o serviço | Sim (`tests/test_api.py`) |
| 6.4 | Devolver `score_bruto` (o `no_degrau_p1` saiu na etapa 8: com Platt não há degraus) | — | Quem consome o score vê o número antes da calibração | Sim |
| 6.5 | SHAP só com `?explicar=true` | Explicar sempre | O SHAP custa mais que o score; um sistema de crédito pontua em lote e só explica quando precisa | Sim |
| 6.6 | Categoria fora do treino vira nulo e aparece em `avisos` na resposta | Recusar a chamada (422) | É o mesmo comportamento do nb04 (ex.: `tipo_renda = 'Empresário'`); recusar travaria clientes reais | Sim |
| 6.7 | App em **Streamlit**, chamando `scoring` direto | Dash, página HTML; app chamando a API | Streamlit faz formulário, sliders e gráficos em Python puro; chamar direto permite usar o app sem a API no ar (a API fica para sistemas) | Sim |
| 6.8 | Scores da validação gravados pelo nb04 em `outputs/tables/nb04_scores_validacao.parquet` (< 1 MB) | Reconstruir a partir de `data/` | `data/` não vai para o git nem para o Docker; o app recalcula a política ao vivo com esse arquivo. O nb04 foi reexecutado e o modelo e `previsoes.csv` ficaram idênticos (hash) | Sim |
| 6.9 | Docker: uma imagem, dois serviços no `docker-compose.yml` | Uma imagem por serviço | API e app usam o mesmo código e o mesmo modelo; uma imagem só é construída uma vez | Sim |
| 6.10 | Fora do escopo: deploy público, autenticação, banco de dados de requisições, re-treino automático | — | Pedido do usuário: tudo roda local | Sim |
| 6.11 | Tutorial leigo de ponta a ponta em `docs/PASSO_A_PASSO.md`, versionado | Arquivo na raiz e fora do git | Decisão do usuário: um arquivo só, que a banca também pode ler | Sim |

## Limitações conhecidas
- **Clientes repetidos entre treino e teste:** 17.271 dos 43.338 clientes da base de modelagem aparecem em mais de um período (inevitável na separação por data). No teste, o AUC é 0,749 para clientes já vistos no treino e 0,640 para novos; para a submissão, 64,7% dos clientes já foram vistos. (Números do target antigo; os atuais estão em `outputs/tables/nb04_clientes_vistos_novos.csv`: AUC no teste 0,656 para já vistos e 0,647 para novos.) O modelo pode reconhecer o cliente. Por isso o desempenho para clientes novos (AUC ≈ 0,64, recall de "não aprovar direto" ≈ 76% no teste) é o mais conservador (`outputs/tables/nb04_clientes_vistos_novos.csv`).
- Viés de seleção: só contratos aprovados têm desfecho. Reject inference fora do escopo.
- Das 131.735 contratações aprovadas, 8.868 não têm parcelas (primeira parcela ainda não venceu); concentram-se em 2024 (12%) e 2025 (74%).
- 2.048 clientes da submissão não têm histórico de empréstimos e 3.769 não têm contrato com parcelas. Desde a etapa 7 o modelo usa o histórico: quem não tem parcela anterior entra como `sem_historico`.


## Etapa 7 — Novo target (DPD > 30, janela fixa) e histórico de atrasos do cliente

Substitui os itens 2.1, 2.3, 2.6, 2.7 e 3.4.

### Critério para adotar H (A + histórico), registrado antes de rodar o nb03
1. Ganho de AUC de H sobre A com IC 95% do bootstrap pareado acima de zero na validação **e** no teste.
2. PSI do score de H (teste × submissão) < 0,25.

Se algum falhar, o modelo final é o A. O PSI de cada variável de histórico e a taxa por faixa são reportados, mas não são critério.

| # | Decisão | Alternativas consideradas | Por que esta |
|---|---|---|---|
| 7.1 | **Momento da previsão** = `data_decisao` (submissão: `data_solicitacao`, limitada à observação de 22/02/2025; nula → observação) | Safra (mês) como momento | A safra fica só para a separação fora do tempo e os relatórios |
| 7.2 | **Target por contrato:** alguma das k = min(6, prazo) primeiras parcelas com **DPD > 30**, medido só até a **data de performance** (vencimento da k-ésima + 31 dias) | Janela de 6 parcelas até a observação (antigo); 12 meses; ancorar na decisão; situação atual do cliente; fotos por cliente em datas de corte. Performance +30 (o atraso da 6ª nunca passaria de 30) ou +60 | O alvo antigo usava atraso posterior à janela e excluía ~24 mil aprovados |
| 7.3 | Contratos com parcelas faltando na janela **entram**, avaliados pelas que existem | Excluir | 95,3% foram encerrados antes do vencimento esperado e 98,8% têm todas as parcelas pagas. Taxa do grupo: 4,7% contra 9,4% (nb02) |
| 7.4 | `qtd_parcelas_planejadas = 0` = **não informado** (k = 6). *Não estava no plano; achado na execução* | Excluir (k = 0) | São 7.061 contratos com parcelas no arquivo |
| 7.5 | 1º vencimento anterior à decisão → fora (197, todos de 2025) | Manter | Datas impossíveis |
| 7.6 | `faixa_atraso_recente` = atraso **vigente** pela parcela em aberto de **vencimento mais recente** | Último atraso pago; vigente pela mais antiga; `meses_desde_ultimo_atraso`; janela de 24 meses | Escolha do usuário. Sensibilidade (nb02): quase igual à "mais antiga" (IV 0,148 × 0,148; alertas 3.257 × 3.286) |
| 7.7 | Atraso no histórico = **mais de 5 dias**; `qtd_atrasos_anteriores` conta todos os conhecidos menos o que define a faixa; sai `atraso_em_aberto` | > 0 dias; manter o indicador | O indicador era redundante com a faixa |
| 7.8 | Cortes mantidos (treino 2017–2022, validação 2023, teste 2024) | Começar em 2018 ou 2019 | AUC na validação 0,677 / 0,677 / 0,675 (teste rápido, antes do plano) |
| 7.9 | **H adotado**; B e C removidos | Manter A | ΔAUC H − A: +0,060 (IC [0,051; 0,070]) na validação e +0,086 (IC [0,074; 0,099]) no teste; PSI do score 0,085. B e C já tinham sido descartados (1.10, 3.3) |
| 7.10 | *(DeLong e algoritmo substituídos pela etapa 8)* **LightGBM**, sem peso de classe | XGBoost; `n_neg/n_pos`; `√` | DeLong p < 0,001 a favor do LightGBM; pesos não melhoram o PR-AUC (0,189 / 0,191 / 0,191) e pioram o Brier (0,068 / 0,161 / 0,080) |
| 7.11 | *(substituído pela etapa 8: regra de atraso)* Parcela em aberto > 30 dias gera **só alerta** | Rejeitar automaticamente | A decisão continua vindo do score |
| 7.12 | p₁ = 0,048 e p₂ = 0,157 (mesma regra de 4.2/4.3); calibração isotônica | — | Recalculados no nb04 |

### Resultados e limitações
- AUC 0,698 (validação) e 0,699 (teste). **Não comparável** ao 0,70 anterior: o target mudou; no novo target, A sozinho fica em 0,638 / 0,613.
- **O teste não confirma a política:** a maioria das métricas fica fora do IC 95% da validação (recall de "não aprovar direto" 77,1% × IC [78,5%; 81,7%]). A taxa subiu de 7,8% para 9,5% e o modelo prevê 7,5% no teste.
- **Faixas altas de atraso têm risco baixo:** taxa no treino de 12,2% (sem histórico), 6,0% (sem atraso), 16,2% (até 30), 9,9% (até 60), 9,9% (até 90) e 5,3% (acima de 90). É seleção: quem estava em atraso quase não foi aprovado, e quem foi tinha algo a favor que o modelo não vê. n pequeno em `ate_60` (171) e `ate_90` (101).
- **Consequência no alerta:** dos 3.257 clientes da submissão em alerta, 1.626 são aprovados direto, e a probabilidade média deles (8,0%) é menor que a geral (8,9%).
- `faixa_atraso_recente` tem PSI 1,03 e `qtd_atrasos_anteriores` 0,19 (treino × submissão): 48,5% de `sem_historico` no treino contra 7,5% na submissão. O ganho vem principalmente de ter ou não histórico.
- Histórico cortado em 2017 (89% dos contratos daquele ano aparecem sem histórico).
- Faixas A e B não se distinguem (na validação B fica um pouco abaixo de A).

### Comparação com o modelo anterior (nb04, seção 13)
O anterior (DPD > 5, sem histórico; guardado em `models/modelo_etapa6.joblib`) e o atual pontuam **os mesmos contratos**, avaliados contra o target atual (DPD > 30).

| Métrica | Anterior, validação | Atual, validação | Anterior, teste | Atual, teste |
|---|---|---|---|---|
| AUC | 0,644 | **0,698** | 0,619 | **0,699** |
| Gini | 0,287 | **0,396** | 0,239 | **0,397** |
| KS | 0,247 | **0,311** | 0,215 | **0,334** |
| PR-AUC | 0,171 | **0,189** | 0,185 | **0,214** |
| Inadimplentes barrados recusando os 40% mais arriscados | 57,8% | **68,2%** | 54,4% | **68,7%** |
| Inadimplência nos 60% aceitos | 5,5% | **4,1%** | 7,2% | **4,9%** |

- A diferença de AUC é significativa nos dois períodos (DeLong p < 0,001).
- **Ressalva:** o anterior foi treinado para outro evento (DPD > 5). A tabela mede qual serve melhor ao objetivo atual, e mistura o efeito do target novo com o do histórico (o efeito isolado do histórico é o H − A do item 7.9).
- As métricas publicadas de cada versão não se comparam entre si: PR-AUC, F1, precision e Brier dependem da frequência do evento (≈ 22% antes, ≈ 9% agora).


## Etapa 8 — Correções da revisão

LightGBM continua como modelo padrão; XGBoost e logística são só referência e não escolhem o algoritmo.

### Critérios registrados em 03/12/2026, antes de rodar os notebooks
- **Janela de 24 meses no histórico + treino desde 2019:** adotar se (a) o PSI de `faixa_atraso_recente` entre treino e submissão for < 0,25 (hoje 1,03) **e** (b) o ΔAUC (nova − atual), com IC 95% do bootstrap por cliente, tiver limite inferior > −0,01 na validação **e** no teste. Se falhar, fica a versão atual e a limitação é registrada.
- **Regra de atraso fora do modelo:** aplicar se alguma faixa de alerta (`ate_60`, `ate_90`, `acima_90`) **não** for de risco alto no treino. Risco alto = limite inferior do IC de Wilson acima da taxa média do treino.
- **Inferência de rejeitados (*fuzzy augmentation*, fator 1):** adotar se o ΔAUC (com RI − sem RI) tiver limite inferior > −0,01 na validação e no teste **e** a PD média dos rejeitados subir.

### Decisões
| # | Decisão | Alternativas consideradas | Por que esta |
|---|---|---|---|
| 8.1 | **Parcela pulada** (não quitada, com parcela posterior quitada) recebe o **atraso da parcela seguinte quitada** | Data do pagamento seguinte (daria 28 a 31 dias, cruzando o corte de 30 conforme o mês); atraso por contrato, com o pagamento abatendo a parcela mais antiga (regra de mercado, CC art. 355) | Escolha do usuário: hipótese de falha de registro, sem efeito de calendário |
| 8.2 | **Janela de 24 meses reprovada**: histórico total, treino desde 2017 (`JANELA_HIST_MESES` e `DATA_INICIO_TREINO` = `None`) | Janela de 24 meses + treino desde 2019 | Falhou nos dois itens do critério (abaixo) |
| 8.3 | **Regra de atraso fora do modelo**: `ate_60` e `ate_90` não são aprovados direto; `acima_90` rejeita. `decisao_modelo` guarda a decisão só do score | Manter só o alerta | Critério registrado: nenhuma das três faixas é de risco alto no treino |
| 8.4 | **`sexo` removido** das variáveis (fica só como coluna meta, para pontuar o modelo da etapa 6) | Manter | Variável sensível que não agrega (IV < 0,02) |
| 8.5 | **Platt** | Isotônica (Brier quase igual: 0,05654 × 0,05655 no CV) | Sem degraus nem empates em p₁ |
| 8.6 | **Bootstrap por cliente** em todos os ICs; DeLong removido | DeLong e bootstrap por contrato | Ambos supõem observações independentes; contratos do mesmo cliente não são |
| 8.7 | **Modelo em uso** retreinado até 2023, calibrado e com cortes em 2024; nº de árvores = n do CV × (n treino+valid / n treino) = 384 | Manter o modelo até 2022; parada antecipada em 2024 | Decisão do usuário. A escala por volume é uma heurística |
| 8.8 | **Inferência de rejeitados adotada** (*fuzzy augmentation*, fator 1; no retreino final os pesos saem do modelo só de aprovados até 2023) | *Hard cutoff*, *parceling*, reponderação; fatores 1,5 e 2 (pioram o AUC) | Passou no critério registrado, mas o efeito é quase nulo |
| 8.9 | Idade fora de [18, 100] vira nulo (a API recusa com 422) | Manter o valor | É erro de `data_nascimento`; os menores de 18 concentravam inadimplência e o modelo aprendia "data errada = risco" |
| 8.10 | Logística: nulo categórico vira "Não informado" | Moda | 32% de `ocupacao` é nula, e a ausência informa (aposentado) |
| 8.11 | **LightGBM** fixo como padrão | Escolher por teste | Pedido do usuário. XGBoost (referência): ΔAUC −0,012 [−0,017; −0,008] na validação e −0,016 [−0,021; −0,010] no teste |

Revalidação dos dados (nb01, seção 6): `renda_anual` (0,3% nula, outliers já em 1.3/1.9) sem mudança; `hora` tem 100 nulas só na submissão (o modelo nunca viu nulo em `hora`); `qtd_filhos >= qtd_membros_familia` em 0,4% dos contratos, só registrado.

### Resultados
- **Parcelas puladas:** 3.075 (0,20%). Inadimplência 8,80% → 7,56%; 1.430 contratos deixam de ser inadimplentes e nenhum passa a ser (`nb02_sensibilidade_puladas.csv`).
- **Janela de 24 meses** (`nb03_janela_historico.csv`): PSI de `faixa_atraso_recente` 1,01 → 0,2504 (limite < 0,25); ΔAUC −0,004 [−0,010; 0,001] na validação e −0,012 [−0,019; −0,005] no teste (limite inferior > −0,01). **Reprovada.**
- **Regra de atraso** (taxa no treino, média 7,9%): `ate_60` 10,5% [6,4; 16,9], `ate_90` 9,2% [4,3; 18,7], `acima_90` 7,3% [4,7; 11,1]. Na submissão muda 278 decisões (8 aprovar → ajuste, 10 aprovar → rejeitar, 260 ajuste → rejeitar).
- **Inferência de rejeitados** (13.573 recusados): ΔAUC +0,001 [−0,001; 0,002] na validação e +0,002 [0,000; 0,004] no teste; PD média dos recusados 0,0837 → 0,0839.
- **Seleção** (modelo até 2022): AUC 0,718 [0,705; 0,731] na validação e 0,709 [0,693; 0,725] no teste. H − A: +0,054 [0,045; 0,063] e +0,082 [0,069; 0,094].
- **Modelo em uso:** p₁ = 0,047, p₂ = 0,154. Submissão: 43,9% aprovar, 38,2% ajuste, 17,9% rejeitar; nenhum cliente com probabilidade exatamente igual a p₁.

### Limitações
- **Sem teste independente** para o modelo em uso. As métricas reportadas são as da etapa de seleção.
- **Pequeno vazamento no histórico:** a parcela pulada só é reconhecida pelo pagamento da seguinte, que pode ser posterior à data do pedido.
- A regra das puladas é uma suposição; se parte for inadimplência real, o target fica otimista.
- `sem_historico` segue desbalanceado (48,5% no treino × 7,5% na submissão; PSI 1,01).
- A inferência de rejeitados não é validável (recusado não tem desfecho).
- Target é atraso precoce (DPD > 30 nas 6 primeiras parcelas), **não** o default de Basileia (90+).
- Calibrar em 2024 é um ponto no tempo; a taxa subiu de 6,4% (2023) para 7,8% (2024).

### Plano de monitoramento (a executar após a implantação)
PSI do score e de cada variável por mês (atenção > 0,10, ação > 0,25); indicador precoce por safra (nb04, seção 12); *back-test* de 2025 quando a safra amadurecer.

## Etapa 9 — Mais variáveis de histórico do cliente

### Registrado em 03/12/2026, antes de rodar
- **Candidatas (lista fechada, point-in-time em `data_ref`):** `max_atraso_12m`, `qtd_atrasos_12m`, `meses_desde_ultimo_atraso`, `pct_parcelas_em_dia`, `qtd_contratos_anteriores`, `meses_relacionamento`, `qtd_recusas_anteriores`, `meses_desde_ultima_recusa`, `qtd_cancelados_anteriores`, `parcela_aberta_sobre_renda`.
- **Filtro por variável** (sem olhar desempenho): sai a que tiver PSI treino × submissão ≥ 0,25 **calculado só nos momentos com histórico** (nas de empréstimos: ao menos um contrato anterior). O PSI incondicional é reportado, não decide, porque repetiria o desequilíbrio de `sem_historico`.
- **Puladas:** se mais de 1% dos momentos com histórico mudarem de valor, as variáveis novas não herdam o atraso da parcela seguinte.
- **Adoção do conjunto I** (H + aprovadas no filtro), na validação: limite inferior do IC 95% do ΔAUC (I − H), bootstrap por cliente, > 0 **e** PSI do score (validação × submissão) < 0,25. **Teste** usado uma vez: veta se o limite inferior for ≤ −0,01.

### Definições
- `data_ref` = data da decisão (histórico) ou data do pedido (submissão). **Atraso conhecido:** parcela vencida há mais de 5 dias e não paga até `venc + 5`; pagamento em `data_ref` ou depois conta como não feito.
- Parcelas: janela de 12 meses pelo vencimento; `pct_parcelas_em_dia` e `parcela_aberta_sobre_renda` usam só parcelas vencidas há mais de 5 dias; meses = dias / 30,4375.
- Contratos: só `data_decisao < data_ref` (o próprio e os do mesmo dia ficam fora). `Oferta não utilizada` não entra em contagem. `status_contrato` não tem data: supõe-se conhecido na `data_decisao` (suposição mais fraca para `Cancelado`).
- Sem histórico: contagens de contratos = 0; o resto fica nulo.
- Fora: comprometimento com parcelas futuras (o arquivo não tem parcelas a vencer e o calendário do treino vazaria).

### Decisões
| # | Decisão | Alternativas consideradas | Por que esta |
|---|---|---|---|
| 9.1 | **Inferência de rejeitados retirada** (substitui a 8.8); `train.aumentar_fuzzy` apagada | Manter | Decisão do usuário, por simplicidade, tomada depois do critério da etapa 8 (que ela tinha passado). Ganho quase nulo (ΔAUC +0,001 / +0,002). H e I foram retreinados sem ela |
| 9.2 | Variáveis novas contam a **parcela pulada como não paga** (`puladas=False`), só nelas; target e H não mudam | Mesma base do H | Critério: 4,07% dos 83.944 momentos com histórico mudavam (limite 1%) |
| 9.3 | Lista própria `HIST_NOVO` e conjunto `FEATURES["I"]` | Pôr as novas em `HIST` | `HIST` faz parte do H: mudaria a referência |
| 9.4 | **`qtd_cancelados_anteriores` reprovada**, com PSI separando zero × algum (1,01 com histórico) | Seguir a regra ao pé da letra (PSI 0,000, aprovada) | **Desvio do registrado, decidido pelo usuário depois de ver o PSI:** com 96% de zeros no treino os quantis de `evaluate.psi` viram uma faixa só e o índice sai 0 à toa. `psi` não foi alterada |
| 9.5 | Reprovadas também `meses_desde_ultimo_atraso` (0,287) e `meses_relacionamento` (1,015) | — | Filtro registrado (efeito calendário) |
| 9.6 | **Conjunto I adotado** (26 variáveis: 19 do H + 7) | Ficar no H | Passou nos três itens do critério (abaixo) |

`parcela_aberta_sobre_renda` também tem muita massa no zero; separando o zero o PSI fica em 0,014 e o veredito não muda.

### Resultados
- **Filtro** (`nb02_historico_novo.csv`): 7 de 10 aprovadas.
- **I − H** (`nb03_historico_novo_delta.csv`): ΔAUC +0,024 [0,018; 0,031] na validação e +0,040 [0,032; 0,050] no teste; PSI do score validação × submissão 0,127 (H: 0,094; faixa de atenção, abaixo do limite).
- **Seleção** (modelo até 2022): AUC 0,742 [0,730; 0,752] na validação e 0,747 [0,733; 0,762] no teste; p₁ = 0,043, p₂ = 0,141.
- **Direção dos efeitos** (SHAP): mais contratos anteriores e mais parcelas em dia reduzem o risco; maior atraso recente aumenta. Sem sinal de vazamento por este exame.
- **Modelo em uso:** 140 árvores, p₁ = 0,057, p₂ = 0,148. Submissão: 56,9% aprovar, 24,8% ajuste, 18,3% rejeitar (antes 43,9 / 38,2 / 17,9). A regra de atraso muda 289 decisões.

### Limitações
- **O teste de 2024 já tinha sido visto** nas etapas anteriores; a prova limpa é a safra de 2025 quando amadurecer.
- **Cliente novo não ganha:** AUC 0,632 / 0,644 (antes 0,638 / 0,646) e aprovação direta de 7% na validação e 25% no teste (antes 10% e 30%). O ganho vem de quem já tem histórico (AUC dos já vistos 0,685 → 0,734 na validação).
- Teste e submissão ficaram mais distinguíveis (AUC adversarial 0,68 → 0,71).
- `qtd_contratos_anteriores` é a variável que mais pesa e cresce com o calendário (PSI 0,199 com histórico): monitorar.
- O Docker não foi testado nesta etapa.
