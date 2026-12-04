from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dados"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42
N_FOLDS = 5
TARGET = "mau"
ID = "id_contrato"
CLIENTE = "id_cliente"

# Alvo: pior atraso >= DPD_MAU dias em parcelas que vencem nos JANELA_MESES primeiros meses
DPD_MAU = 60
JANELA_MESES = 12
DATA_REF = pd.Timestamp("2025-02-22")  # última data observada em historico_parcelas

# Política: score = OFFSET + FACTOR * ln(odds bom:mau)
SCORE_ANCHOR = 600  # pontos
SCORE_ODDS = 50  # odds 50:1 na âncora
SCORE_PDO = 40  # pontos para dobrar a odds
LGD = 0.45  # Basileia IRB foundation, crédito sem garantia
GANHO_BOM = 0.10  # ganho por bom pagador, fração do valor liberado (EAD)
