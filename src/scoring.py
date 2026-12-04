"""Núcleo de pontuação usado pela API (api/main.py) e pelo app (app/streamlit_app.py).

Recebe um DataFrame com as variáveis de `features.FEATURES["I"]` (já derivadas, como em
`features.base_submissao`) e devolve probabilidade calibrada, decisão da política e avisos.
"""
import warnings
from functools import lru_cache

import joblib
import pandas as pd

import policy as po
import train as tr
from config import MODELOS
from features import FAIXAS_ALERTA

@lru_cache
def carregar(caminho=MODELOS / "modelo_final.joblib") -> dict:
    """Artefato do nb04 (pickle: carregue só arquivos gerados por você)."""
    return joblib.load(caminho)


def _x(df: pd.DataFrame):
    a = carregar()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        X = tr.preparar(df, a["features"], a["categorias"])
    return X, [str(x.message) for x in w if issubclass(x.category, UserWarning)]


def pontuar(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """(tabela por cliente, avisos). Avisos = categorias fora do treino que viraram nulo."""
    a = carregar()
    X, avisos = _x(df)
    bruto = a["modelo"].predict_proba(X)[:, 1]
    prob = a["calibrador"](bruto)
    faixa = po.faixa(prob, a["cortes_faixas"]).values
    decisao = pd.Series(faixa).map(po.DECISAO).values
    return pd.DataFrame({"probabilidade": prob, "score_bruto": bruto,
                         # `decisao_modelo` vem só do score; `decisao` aplica a regra de atraso (etapa 8)
                         "decisao": po.aplicar_regra_atraso(decisao, df["faixa_atraso_recente"]),
                         "decisao_modelo": decisao, "faixa_gestao": faixa,
                         # parcela em aberto há > 30 dias
                         "alerta_atraso_aberto": df["faixa_atraso_recente"].isin(FAIXAS_ALERTA).values},
                        index=df.index), avisos


@lru_cache
def _explicador():
    import shap  # import pesado: só quando pedem explicação
    return shap.TreeExplainer(carregar()["modelo"])


def explicar(df: pd.DataFrame, top: int = 6) -> list[dict]:
    """Por cliente, as `top` maiores contribuições SHAP em log-odds do **score bruto** (não somam à probabilidade calibrada)."""
    X, _ = _x(df)
    v = _explicador()(X).values
    v = v[:, :, 1] if v.ndim == 3 else v
    return [pd.Series(linha, index=X.columns).sort_values(key=abs, ascending=False).head(top).round(4).to_dict()
            for linha in v]
