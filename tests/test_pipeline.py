import numpy as np
import pandas as pd

from src.clean import corrige_escala, norm_cat, parse_data, parse_hora, parse_renda
from src.target import build_target, dpd
from src.metrics import psi
from src.features import _parcelas
from src.split import make_split
from src.scorecard import bandas, lucro, pd_to_score, score_to_pd, spread_risco

T = pd.Timestamp


def test_norm_cat_unifica_grafias_e_nulos():
    s = pd.Series(["Masculino", "MASCULINO", "Feminino ", "feminino", "Feminino", "Não informado", "nao", "Não"])
    assert norm_cat(s).tolist()[:5] == ["Masculino", "Masculino", "Feminino", "Feminino", "Feminino"]
    assert pd.isna(norm_cat(s).iloc[5]) and norm_cat(s).iloc[6] == norm_cat(s).iloc[7]


def test_parsers():
    assert parse_renda(pd.Series(["R$ 90.000,00", "-5,00", "não informado", "1.000,50", "9.000.000,00"])).tolist()[3] == 1000.5
    assert parse_renda(pd.Series(["-5,00", "não informado", "0,00", "9.000.000,00"])).isna().all()
    d = parse_data(pd.Series(["2025-02-24", "24/02/2025", "2025-13-01", "31/02/1990"]))
    assert d.iloc[0] == d.iloc[1] == T("2025-02-24") and d.iloc[2:].isna().all()
    assert parse_hora(pd.Series(["09:10:00", "-1:00:00", "25:00:00"])).tolist()[0] == 9
    assert parse_hora(pd.Series(["-1:00:00", "25:00:00"])).isna().all()
    assert corrige_escala(pd.Series([67500000.0, 700000.0]), pd.Series([675000.0, 675000.0])).tolist() == [675000.0, 700000.0]


def test_dpd_conta_atraso_ate_a_data_e_parcela_em_aberto():
    v = pd.DataFrame({"vencimento": [T("2024-01-01")] * 3, "pagamento": [T("2023-12-25"), T("2024-03-01"), pd.NaT]})
    assert dpd(v, T("2024-04-01")).tolist() == [0, 60, 91]
    assert dpd(v, T("2024-02-01")).tolist() == [0, 31, 31]  # o atraso pago depois de `ate` não é visível


def test_alvo_usa_janela_de_12_meses_e_so_contratos_maduros():
    hist = pd.DataFrame({"id_contrato": [1, 2, 3], "id_cliente": 1, "status_contrato": "Aprovado",
                         "data_decisao": [T("2022-12-01"), T("2022-12-01"), T("2024-11-01")],
                         "data_primeiro_vencimento": [T("2023-01-01"), T("2023-01-01"), T("2024-12-01")]})
    venc = pd.DataFrame({"id_contrato": [1, 2, 2, 3], "id_cliente": 1,
                         "vencimento": [T("2023-03-01"), T("2023-03-01"), T("2023-06-01"), T("2024-12-01")],
                         "pagamento": [T("2023-05-15"), T("2023-03-01"), T("2023-06-20"), T("2025-02-20")]})
    # contrato 3 é imaturo; 1 atrasou 75 dias (mau); 2 atrasou só 19
    alvo = build_target(hist, venc).set_index("id_contrato")
    assert list(alvo.index) == [1, 2] and alvo["mau"].tolist() == [1, 0]


def test_features_de_parcelas_sao_point_in_time():
    base = pd.DataFrame({"id_cliente": [1, 1], "data_pedido": [T("2024-02-01"), T("2024-06-01")]})
    venc = pd.DataFrame({"id_contrato": 9, "id_cliente": 1, "vencimento": [T("2024-01-01"), T("2024-03-01")],
                         "pagamento": [T("2024-01-01"), T("2024-05-30")], "esperado": 10.0, "pago": 10.0})
    f = _parcelas(base, venc)
    # no 1º pedido a parcela de março (paga com 90 dias de atraso) ainda não existia
    assert f.loc[0, "parc_qtd"] == 1 and f.loc[0, "parc_dpd_max"] == 0
    assert f.loc[1, "parc_qtd"] == 2 and f.loc[1, "parc_dpd_max"] == 90


def test_score_e_faixas():
    p = np.array([0.01, 0.05, 0.2])
    assert np.all(np.diff(pd_to_score(p)) < 0) and np.allclose(score_to_pd(pd_to_score(p)), p)
    assert bandas([0.01, 0.04, 0.08, 0.12, 0.3], cutoff=0.2).tolist() == list("ABCDE")
    assert lucro([0, 1], [0.1, 0.1], [100, 100], 0.2, ganho=0.1, lgd=0.45) == 10 - 45
    assert np.isclose(spread_risco(0.5, 0.45), 0.45)


def test_psi():
    x = np.random.default_rng(0).normal(size=5000)
    assert psi(x, x) < 1e-9 and psi(x, x + 1) > 0.25


def test_split_fora_do_tempo_e_folds_por_cliente():
    n = 200
    df = pd.DataFrame({"id_contrato": range(n), "id_cliente": np.arange(n) // 2, "mau": np.arange(n) % 7 == 0,
                       "data_pedido": pd.date_range("2020-01-01", periods=n)})
    s = make_split(df)
    assert s["split"].tolist() == ["treino"] * 140 + ["validacao"] * 30 + ["teste"] * 30
    t = s[s["split"] == "treino"].assign(c=df["id_cliente"])
    assert t["fold"].notna().all() and (t.groupby("c")["fold"].nunique() == 1).all() and s.loc[140:, "fold"].isna().all()
