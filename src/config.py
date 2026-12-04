"""Caminhos, seed e constantes do projeto (valores definidos em docs/PLANO.md)."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DADOS = RAIZ / "dados"
OUTPUTS = RAIZ / "outputs"
SUBMISSAO = RAIZ / "submissao"

SEED = 42

N_PARCELAS_JANELA = 6          # performance window
DPD_TARGET = 30                # inadimplente: DPD > 30 dias numa parcela da janela (DECISOES, etapa 7)
DPD_ATRASO_HIST = 5            # no histórico do cliente, atraso = mais de 5 dias
JANELA_HIST_MESES = None       # histórico: tudo (24 meses reprovou no critério da etapa 8)
TOL_QUITACAO = 0.01            # centavos: pago >= previsto - tol => quitada
RECALL_ALVO = 0.80             # política: recall mínimo da zona "não aprovar direto"
LGD_CENARIOS = (0.45, 0.60, 0.75)
DATA_OBSERVACAO = "2025-02-22"  # máx. data_real_pagamento e vencimento em historico_parcelas (nb01)

# separação fora do tempo, pela data de decisão do contrato
DATA_INICIO_TREINO = None          # treino desde o início da base (2019 reprovou junto com a janela)
DATA_CORTE_TREINO = "2022-12-31"   # treino: decisões até esta data
DATA_CORTE_VALID = "2023-12-31"    # validação: até esta data; teste: depois
MODELOS = RAIZ / "models"           # modelo final (nb04)
GERADOS = RAIZ / "data"            # bases geradas (ignorado pelo git; reproduz-se pelo nb02)
