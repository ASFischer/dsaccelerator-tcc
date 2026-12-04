import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features as ft

OBS = pd.Timestamp("2025-02-22")


def _par(contrato, inicio, pagamentos=None, n=6, versoes=None):
    """`n` parcelas mensais de 100. pagamentos[i] = lista de (atraso_em_dias, valor); atraso None = não paga."""
    linhas = []
    for i in range(1, n + 1):
        venc = pd.Timestamp(inicio) + pd.DateOffset(months=i - 1)
        for atraso, valor in (pagamentos or {}).get(i, [(0, 100)]):
            for v, prev in (versoes or {}).get(i, [(1, 100)]):
                linhas.append(dict(id_contrato=contrato, id_cliente=1, versao_parcela=v, numero_parcela=i,
                                   data_prevista_pagamento=venc, valor_previsto_parcela=prev,
                                   data_real_pagamento=pd.NaT if atraso is None else venc + pd.Timedelta(days=atraso),
                                   valor_pago_parcela=np.nan if atraso is None else valor))
    return pd.DataFrame(linhas)


NAO_PAGA = [(None, None)]


def test_target():
    casos = {  # contrato: (parcelas, planejadas, data de decisão)
        1: (_par(1, "2024-01-10", {3: [(30, 100)]}), 6, "2023-12-01"),           # 30 dias: adimplente
        2: (_par(2, "2024-01-10", {3: [(31, 100)]}), 6, "2023-12-01"),           # 31 dias: inadimplente
        3: (_par(3, "2024-01-10", {6: NAO_PAGA}), 6, "2023-12-01"),              # 6ª não paga: janela completa
        4: (_par(4, "2024-01-10", {1: [(200, 100)]}), 12, "2023-12-01"),         # atraso cortado na performance
        5: (_par(5, "2024-09-19"), 6, "2024-08-01"),                             # performance no futuro
        6: (_par(6, "2024-01-10", n=2), 12, "2023-12-01"),                       # quitação antecipada sem atraso
        7: (_par(7, "2024-01-10", {2: [(40, 100)]}, n=2), 12, "2023-12-01"),     # parcelas faltando e atraso
        8: (_par(8, "2024-01-10"), 6, "2024-02-01"),                             # 1º vencimento antes da decisão
        9: (_par(9, "2024-01-10", {4: NAO_PAGA}, n=4), 4, "2023-12-01"),         # contrato de 4 parcelas
        10: (_par(10, "2024-01-10", {2: [(0, 60), (40, 40)]}), 6, "2023-12-01"),  # parcial: quita no 2º pagamento
        13: (_par(13, "2024-01-10", {2: NAO_PAGA}), 0, "2023-12-01"),              # prazo 0 = não informado
        11: (_par(11, "2024-01-10", versoes={2: [(1, 40), (2, 60)]}), 6, "2023-12-01"),  # versões não somam o pago
    }
    ap = pd.DataFrame([{"id_contrato": c, "qtd_parcelas_planejadas": q, "data_decisao": pd.Timestamp(d)}
                       for c, (_, q, d) in casos.items()] +
                      [{"id_contrato": 12, "qtd_parcelas_planejadas": 6, "data_decisao": pd.Timestamp("2025-02-01")}])
    par = pd.concat([p for p, _, _ in casos.values()])
    t = ft.construir_target(ft.consolidar_parcelas(par), ap, OBS).set_index("id_contrato")
    assert t.target.loc[[1, 2, 3, 4, 6, 7, 9, 10, 11, 13]].tolist() == [0, 1, 1, 1, 0, 1, 1, 1, 0, 0]  # 13: pulada herda o atraso 0
    assert t.data_performance.loc[1] == pd.Timestamp("2024-06-10") + pd.Timedelta(days=31)
    assert t.data_performance.loc[9] == pd.Timestamp("2024-04-10") + pd.Timedelta(days=31)
    assert t.dpd_max.loc[4] == (t.data_performance.loc[4] - pd.Timestamp("2024-01-10")).days < 200
    assert t.target.loc[[5, 8, 12]].isna().all()
    assert t.motivo_fora.loc[[5, 8, 12]].tolist() == ["imaturo", "data inconsistente", "sem parcelas"]


def _hist(parcelas, data_ref, **kw):
    pc = ft.consolidar_parcelas(parcelas)
    r = ft.historico_cliente(pc, pd.DataFrame({"id_cliente": [1], "data_ref": [pd.Timestamp(data_ref)]}), **kw)
    return r.faixa_atraso_recente[0], r.qtd_atrasos_anteriores[0]


def test_historico_point_in_time():
    um = lambda venc, pagamento, c=1: _par(c, venc, {1: pagamento}, n=1)
    # vencimento depois de data_ref é ignorado (é o caso do próprio contrato)
    assert _hist(um("2024-05-10", NAO_PAGA), "2024-05-01") == ("sem_historico", 0)
    # paga depois de data_ref conta como em aberto; paga antes não define a faixa
    assert _hist(um("2024-01-10", [(100, 100)]), "2024-02-20") == ("ate_60", 0)
    assert _hist(um("2024-01-10", [(100, 100)]), "2024-12-01") == ("sem_atraso", 1)
    # em aberto há 5 dias é ignorada; com 6 já é atraso
    assert _hist(um("2024-01-10", NAO_PAGA), "2024-01-15") == ("sem_atraso", 0)
    assert _hist(um("2024-01-10", NAO_PAGA), "2024-01-16") == ("ate_30", 0)
    # março em aberto há 90+ dias e maio paga com atraso -> a faixa vem de março; maio entra na contagem
    marco_maio = pd.concat([um("2024-03-01", NAO_PAGA), um("2024-05-01", [(10, 100)], c=2)])
    assert _hist(marco_maio, "2024-06-15") == ("acima_90", 1)
    # várias em aberto: vale a de vencimento mais recente (a mais antiga só na sensibilidade)
    duas = pd.concat([um("2024-01-10", NAO_PAGA), um("2024-04-10", NAO_PAGA, c=2)])
    assert _hist(duas, "2024-04-20") == ("ate_30", 1)
    assert _hist(duas, "2024-04-20", mais_antiga=True) == ("acima_90", 1)


def test_parcelas_puladas():
    atrasos = lambda pc: (pc.data_conclusao - pc.venc).dt.days.tolist()
    leve = _par(1, "2024-01-10", {2: NAO_PAGA, 3: [(10, 100)]}, n=3)
    pc = ft.consolidar_parcelas(leve)
    assert atrasos(pc) == [0, 10, 10] and pc.pulada.tolist() == [False, True, False] and not pc.quitada[1]
    grave = _par(2, "2024-01-10", {2: NAO_PAGA, 3: [(40, 100)]}, n=3)
    assert atrasos(ft.consolidar_parcelas(grave)) == [0, 40, 40]
    ap = pd.DataFrame({"id_contrato": [1, 2], "qtd_parcelas_planejadas": 3, "data_decisao": pd.Timestamp("2023-12-01")})
    par = pd.concat([leve, grave])
    assert ft.construir_target(ft.consolidar_parcelas(par), ap, OBS).target.tolist() == [0, 1]
    assert ft.construir_target(ft.consolidar_parcelas(par, puladas=False), ap, OBS).target.tolist() == [1, 1]
    ultima = ft.consolidar_parcelas(_par(3, "2024-01-10", {3: NAO_PAGA}, n=3))
    assert pd.isna(ultima.data_conclusao[2]) and not ultima.pulada.any()
    assert ft.consolidar_parcelas(leve, puladas=False).data_conclusao.isna().tolist() == [False, True, False]


def test_historico_janela():
    p = _par(1, "2022-01-10", {1: NAO_PAGA}, n=1)
    assert _hist(p, "2024-02-10", janela_meses=24) == ("sem_historico", 0)  # venceu há 25 meses
    assert _hist(p, "2023-12-10", janela_meses=24) == ("acima_90", 0)       # há 23 meses
    assert _hist(p, "2024-02-10", janela_meses=None) == ("acima_90", 0)


def test_base_so_tem_colunas_da_submissao():
    pos_decisao = {"status_contrato", "data_liberacao", "data_encerramento", "taxa_juros_padrao", "dpd_max"}
    usadas = set(sum(ft.FEATURES.values(), []))
    assert not usadas & pos_decisao
    sub_cols = {"tipo_contrato", "valor_credito", "valor_bem", "valor_parcela", "dia_semana_solicitacao", "hora_solicitacao"}
    assert {"tipo_contrato", "dia_semana_solicitacao"} <= sub_cols and set(ft.VALORES) <= sub_cols


def _novo(data_ref, pagamentos=None, contratos=(), renda=1000.0, n=4):
    par = ft.consolidar_parcelas(_par(1, "2024-01-10", pagamentos, n=n))  # vencimentos de 10/jan a 10/abr
    emp = pd.DataFrame(contratos, columns=["data_decisao", "status_contrato"]).assign(id_cliente=1)
    emp["data_decisao"] = pd.to_datetime(emp.data_decisao)
    cad = pd.DataFrame({"id_cliente": [1], "renda_anual": [renda]})
    momentos = pd.DataFrame({"id_cliente": [1], "data_ref": [pd.Timestamp(data_ref)]})
    return ft.historico_cliente_novo(par, emp, cad, momentos).iloc[0]


def test_historico_novo_parcelas():
    # jan em dia; fev paga com 20 dias; mar em aberto; abr vence 3 dias antes de data_ref (tolerância: fora)
    h = _novo("2024-04-13", {2: [(20, 100)], 3: NAO_PAGA, 4: NAO_PAGA})
    assert h.max_atraso_12m == 34 and h.qtd_atrasos_12m == 2 and h.pct_parcelas_em_dia == pytest.approx(1 / 3)
    assert h.meses_desde_ultimo_atraso == pytest.approx(34 / ft.DIAS_MES)
    assert h.parcela_aberta_sobre_renda == pytest.approx(0.1)
    # pagamento em data_ref ou depois conta como não feito
    h = _novo("2024-02-20", {1: [(41, 100)]}, n=1)
    assert h.max_atraso_12m == 41 and h.parcela_aberta_sobre_renda == pytest.approx(0.1)
    # atraso com mais de 12 meses: sai das janelas, mas continua no "desde o último" e no percentual
    h = _novo("2025-06-01", {1: [(30, 100)]}, n=1)
    assert pd.isna(h.max_atraso_12m) and h.qtd_atrasos_12m == 0 and h.pct_parcelas_em_dia == 0
    assert h.meses_desde_ultimo_atraso > 12 and h.parcela_aberta_sobre_renda == 0
    h = _novo("2024-06-01", renda=0.0)
    assert pd.isna(h.meses_desde_ultimo_atraso) and pd.isna(h.parcela_aberta_sobre_renda)


def test_historico_novo_contratos():
    h = _novo("2024-03-01", contratos=[("2023-03-01", "Cancelado"), ("2023-09-01", "Aprovado"),
                                      ("2023-12-01", "Recusado"), ("2024-01-01", "Recusado"),
                                      ("2024-02-01", "Oferta não utilizada"),
                                      ("2024-03-01", "Aprovado"), ("2024-05-01", "Recusado")])  # data_ref ou depois: fora
    assert (h.qtd_contratos_anteriores, h.qtd_recusas_anteriores, h.qtd_cancelados_anteriores) == (1, 2, 1)
    assert h.meses_relacionamento == pytest.approx(366 / ft.DIAS_MES)
    assert h.meses_desde_ultima_recusa == pytest.approx(60 / ft.DIAS_MES)


def test_historico_novo_sem_historico():
    h = _novo("2023-12-01")
    contagens = ["qtd_contratos_anteriores", "qtd_recusas_anteriores", "qtd_cancelados_anteriores"]
    assert (h[contagens] == 0).all() and h[[c for c in ft.HIST_NOVO if c not in contagens]].isna().all()


def test_historico_novo_pulada_nao_herda():
    h = _novo("2024-06-01", {2: NAO_PAGA})  # fev pulada: em aberto, sem herdar o atraso 0 de março
    assert h.qtd_atrasos_12m == 1 and h.parcela_aberta_sobre_renda == pytest.approx(0.1)
