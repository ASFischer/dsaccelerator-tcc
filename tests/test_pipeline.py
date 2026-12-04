import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features as ft
import policy as po
import train as tr

OBS = pd.Timestamp("2025-02-22")


def test_submissao_uma_linha_por_cliente_com_features():
    sub = pd.DataFrame({"id_cliente": [1, 2, 3], "tipo_contrato": ["a"] * 3, "valor_credito": [10., 20., 30.],
                        "valor_bem": [9., 19., 29.], "valor_parcela": [1., 2., 3.], "dia_semana_solicitacao": ["x"] * 3,
                        "hora_solicitacao": ["10:00:00"] * 3, "data_solicitacao": pd.to_datetime(["2024-05-01", None, "2024-06-01"])})
    cad = pd.DataFrame({"id_cliente": [1, 2, 3], "data_nascimento": pd.to_datetime(["1980-01-01"] * 3)})
    momentos = ft.momentos_submissao(sub, OBS)
    assert momentos.data_ref.tolist() == [pd.Timestamp("2024-05-01"), OBS, pd.Timestamp("2024-06-01")]
    hist = momentos.assign(faixa_atraso_recente="sem_atraso", qtd_atrasos_anteriores=0)
    out = ft.base_submissao(sub, cad, OBS, hist)
    assert len(out) == 3 and out.id_cliente.is_unique
    assert out.idade.notna().all()  # data de solicitação nula -> usa a data de observação
    assert out.faixa_atraso_recente.eq("sem_atraso").all()


def test_idade_invalida_vira_nula():
    sub = pd.DataFrame({"id_cliente": [1, 2, 3], "hora_solicitacao": ["10:00:00"] * 3,
                        "data_solicitacao": pd.to_datetime(["2024-05-01"] * 3)})
    cad = pd.DataFrame({"id_cliente": [1, 2, 3], "data_nascimento": pd.to_datetime(["2030-01-01", "1900-01-01", "1980-05-01"])})
    hist = sub[["id_cliente"]].assign(faixa_atraso_recente="sem_atraso", qtd_atrasos_anteriores=0)
    assert ft.base_submissao(sub, cad, OBS, hist).idade.isna().tolist() == [True, True, False]


def test_peso_amostra():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.random(600), "b": rng.random(600)})
    y = (rng.random(600) < X.a).astype(int)
    w = np.r_[np.ones(300), np.zeros(300)]
    trocado = np.r_[y[:300], 1 - y[300:]]  # rótulo de linha com peso zero não pode mudar o modelo
    p = [tr.treinar("lgbm", {}, 20, X, alvo, peso_amostra=w)[0].predict_proba(X)[:, 1] for alvo in (y, trocado)]
    assert np.allclose(*p)


def test_categoria_nova_avisa_e_vira_nula():
    treino = pd.DataFrame({"tipo_renda": ["F", "M", "F"], "idade": [30, 40, 50]})
    cats = tr.categorias_do_treino(treino)
    novo = pd.DataFrame({"tipo_renda": ["F", "X"], "idade": [30, 31]})
    with pytest.warns(UserWarning, match="tipo_renda"):
        X = tr.preparar(novo, ["tipo_renda", "idade"], cats)
    assert X.tipo_renda.isna().tolist() == [False, True]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tr.preparar(treino, ["tipo_renda", "idade"], cats)  # sem categoria nova, sem aviso


def test_cortes_da_politica():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    p1 = po.corte_p1(y, p, 0.95)
    assert y[p >= p1].sum() / y.sum() >= 0.95 and y[p >= p1 + 0.01].sum() / y.sum() < 0.95
    p2 = po.corte_p2(y, p, p1)
    assert p2 > p1
    cf = po.cortes_faixas(p, p1, p2)
    assert cf == sorted(cf)
    assert set(po.faixa(p, cf)) == set(po.FAIXAS)
    with pytest.raises(AssertionError, match="zona de ajuste vazia"):
        po.cortes_faixas(p, p2, p2)


def test_calibrador_monotono_e_wilson():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 5000)
    y = (rng.uniform(0, 1, 5000) < p ** 2).astype(int)
    for metodo in ("platt", "isotonica"):
        q = po.Calibrador(metodo, p, y)(np.sort(p))
        assert np.all(np.diff(q) >= 0) and q.min() >= 0 and q.max() <= 1
    lo, hi = po.wilson(10, 100)
    assert lo < 0.1 < hi and 0 < lo and hi < 1


def test_regra_de_atraso():
    decisoes = ["aprovar", "aprovar com ajuste", "rejeitar"]
    for f in ft.FAIXAS_ATRASO:
        esperado = (["rejeitar"] * 3 if f == "acima_90" else
                    ["aprovar com ajuste", "aprovar com ajuste", "rejeitar"] if f in ft.FAIXAS_ALERTA else decisoes)
        assert po.aplicar_regra_atraso(decisoes, [f] * 3).tolist() == esperado


def test_previsoes_geradas_consistentes():
    f = Path(__file__).resolve().parents[1] / "submissao" / "previsoes.csv"
    if not f.exists():
        pytest.skip("rode o nb04 para gerar submissao/previsoes.csv")
    d = pd.read_csv(f)
    assert d.id_cliente.is_unique and d.probabilidade.between(0, 1).all()
    assert (d.decisao_modelo == d.faixa_gestao.map(po.DECISAO)).all()
    mudou = d[d.decisao != d.decisao_modelo]  # só a regra de atraso muda, e sempre para mais restritivo
    assert set(zip(mudou.decisao_modelo, mudou.decisao)) <= {("aprovar", "aprovar com ajuste"), ("aprovar", "rejeitar"),
                                                             ("aprovar com ajuste", "rejeitar")}


def test_modelo_final_reproduz_previsoes():
    raiz = Path(__file__).resolve().parents[1]
    arq, prev, base = raiz / "models" / "modelo_final.joblib", raiz / "submissao" / "previsoes.csv", raiz / "data" / "base_submissao_features.parquet"
    if not (arq.exists() and prev.exists() and base.exists()):
        pytest.skip("rode os notebooks para gerar o modelo, as previsões e a base de submissão")
    import joblib
    a, bs, d = joblib.load(arq), pd.read_parquet(base), pd.read_csv(prev)
    q = a["calibrador"](a["modelo"].predict_proba(tr.preparar(bs, a["features"], a["categorias"]))[:, 1])
    assert np.allclose(q, d.probabilidade.values)
    assert a["p1"] < a["p2"]
