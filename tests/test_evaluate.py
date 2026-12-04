import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import evaluate as ev
import features as ft


def test_limiar_e_metricas_contra_contagem_manual():
    y, p = [1, 1, 0, 0, 0, 1], [.9, .8, .7, .4, .2, .3]
    lim = ev.limiar_max_f1(y, p)
    assert lim == pytest.approx(.8)  # TP=2, FP=0, FN=1: precision 1, recall 2/3, F1 0,8 (o máximo)
    m = ev.metricas(y, p, lim)
    assert m["recall"] == pytest.approx(2 / 3) and m["precision"] == pytest.approx(1) and m["f1"] == pytest.approx(.8)
    assert m["taxa_aprovacao"] == pytest.approx(4 / 6)


def test_indices_por_cliente():
    rng = np.random.default_rng(0)
    assert len(ev.indices_por_cliente(np.arange(50), rng)) == 50
    grupos = np.array([7, 1, 7, 2, 7, 3])  # o cliente 7 tem 3 contratos
    for _ in range(50):
        v = np.bincount(ev.indices_por_cliente(grupos, rng), minlength=6)
        assert v[0] == v[2] == v[4]  # os 3 aparecem sempre juntos


def test_separacao_oot_exige_data_de_decisao():
    datas = pd.Series(pd.to_datetime(["2022-06-01", "2023-06-01", "2024-06-01"]))
    assert ft.separar_oot(datas).tolist() == ["treino", "valid", "teste"]
    antigas = pd.Series(pd.to_datetime(["2018-12-31", "2019-01-01"]))
    assert ft.separar_oot(antigas, inicio="2019-01-01").tolist() == ["fora", "treino"]
    assert ft.separar_oot(antigas, inicio=None).tolist() == ["treino", "treino"]
    with pytest.raises(AssertionError, match="data_decisao nula"):
        ft.separar_oot(pd.Series(pd.to_datetime(["2022-06-01", None])))
