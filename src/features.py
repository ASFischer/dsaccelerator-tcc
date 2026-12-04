"""Features point-in-time: tudo o que o banco sabia do cliente ANTES da data do pedido.

Treino (contratos com alvo) e submissão passam pela mesma função, então as variáveis são idênticas.
"""
import numpy as np
import pandas as pd

from src.config import CLIENTE, ID, INTERIM, PROCESSED, TARGET
from src.target import dpd, parcelas_por_vencimento

CONTRATO = ["tipo_contrato", "valor_credito", "valor_bem", "valor_parcela", "dia_semana_solicitacao", "hora_solicitacao"]
META = [ID, CLIENTE, "data_pedido", TARGET, "origem", "dpd_max_janela", "split", "fold"]
# sexo fica fora do modelo por política (não discriminação); só entra na auditoria
CADASTRO_FORA = ["sexo", "data_nascimento"]
# sem poder preditivo (AUC univariada 0,52; tirá-las não muda a AUC da CV) e com o maior PSI treino -> submissão
SEM_PESO = ["valor_bem", "valor_credito"]


def _hist(base: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    h = base[[CLIENTE, "data_pedido"]].reset_index().merge(hist, on=CLIENTE)
    h = h[h["data_decisao"] < h["data_pedido"]]
    h = h.assign(dias=(h["data_pedido"] - h["data_decisao"]).dt.days,
                 aprov=h["status_contrato"] == "Aprovado", recus=h["status_contrato"] == "Recusado",
                 canc=h["status_contrato"] == "Cancelado", rec_hist=h["motivo_recusa"] == "Histórico de crédito")
    h["rec12"] = h["dias"] <= 365
    h["credito_aprov"] = h["valor_credito"].where(h["aprov"])
    g = h.groupby("index")
    out = pd.DataFrame({
        "hist_qtd_pedidos": g.size(), "hist_qtd_aprovados": g["aprov"].sum(), "hist_qtd_recusados": g["recus"].sum(),
        "hist_qtd_cancelados": g["canc"].sum(), "hist_recusas_historico_credito": g["rec_hist"].sum(),
        "hist_pedidos_12m": g["rec12"].sum(),
        "hist_dias_ultimo_pedido": g["dias"].min(), "hist_dias_primeiro_pedido": g["dias"].max(),
        "hist_credito_medio_aprovado": g["credito_aprov"].mean(),
    })
    out["hist_taxa_recusa"] = out["hist_qtd_recusados"] / out["hist_qtd_pedidos"]
    return out


def _parcelas(base: pd.DataFrame, venc: pd.DataFrame) -> pd.DataFrame:
    p = base[[CLIENTE, "data_pedido"]].reset_index().merge(venc, on=CLIENTE)
    p = p[p["vencimento"] < p["data_pedido"]]
    p["dpd"] = dpd(p, p["data_pedido"])
    pago = p["pagamento"] <= p["data_pedido"]
    p = p.assign(atraso=p["dpd"] > 0, atraso30=p["dpd"] >= 30, recente=p["vencimento"] >= p["data_pedido"] - pd.Timedelta(days=365),
                 em_aberto_atrasada=~pago, antecipacao=(p["vencimento"] - p["pagamento"]).dt.days.where(pago),
                 pago_ok=p["pago"].where(pago), esperado_ok=p["esperado"].where(pago))
    p["venc_atraso"] = p["vencimento"].where(p["atraso"])
    rec = p[p["recente"]].groupby("index")
    g = p.groupby("index")
    return pd.DataFrame({
        "parc_qtd": g.size(), "parc_dpd_medio": g["dpd"].mean(), "parc_dpd_max": g["dpd"].max(),
        "parc_pct_atraso": g["atraso"].mean(), "parc_pct_atraso_30": g["atraso30"].mean(),
        "parc_dpd_max_12m": rec["dpd"].max(), "parc_pct_atraso_12m": rec["atraso"].mean(),
        "parc_qtd_em_aberto_atrasadas": g["em_aberto_atrasada"].sum(),
        "parc_dias_antecipacao_medio": g["antecipacao"].mean(),
        "parc_razao_pago": g["pago_ok"].sum() / g["esperado_ok"].sum().replace(0, np.nan),
        "parc_dias_ultimo_atraso": (base["data_pedido"] - g["venc_atraso"].max()).dt.days,
        "parc_qtd_contratos": g[ID].nunique(),
    })


def build(base: pd.DataFrame, cad: pd.DataFrame, hist: pd.DataFrame, venc: pd.DataFrame) -> pd.DataFrame:
    """base: uma linha por pedido com CLIENTE, data_pedido e as colunas de CONTRATO."""
    X = base.join(cad.set_index(CLIENTE), on=CLIENTE)
    X["idade"] = (X["data_pedido"] - X["data_nascimento"]).dt.days / 365.25
    X = X.drop(columns=CADASTRO_FORA)
    X["prazo_implicito"] = X["valor_credito"] / X["valor_parcela"]
    X["credito_sobre_bem"] = X["valor_credito"] / X["valor_bem"]
    X["parcela_sobre_renda"] = X["valor_parcela"] / X["renda_anual"]
    X["credito_sobre_renda"] = X["valor_credito"] / X["renda_anual"]
    X["renda_per_capita"] = X["renda_anual"] / X["qtd_membros_familia"]
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.join(_hist(base, hist)).join(_parcelas(base, venc))
    contagens = [c for c in X if c.startswith(("hist_qtd", "hist_rec", "hist_pedidos", "parc_qtd"))]
    X[contagens] = X[contagens].fillna(0)  # sem histórico = zero pedidos/parcelas, não "desconhecido"
    for c in X.columns[X.dtypes == "str"]:
        X[c] = X[c].astype("category")
    return X


def feature_names(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if c not in META + SEM_PESO]


def main():
    cad = pd.read_parquet(INTERIM / "base_cadastral.parquet")
    hist = pd.read_parquet(INTERIM / "historico_emprestimos.parquet")
    venc = parcelas_por_vencimento(pd.read_parquet(INTERIM / "historico_parcelas.parquet"))
    alvo = pd.read_parquet(INTERIM / "alvo.parquet")
    sub = pd.read_parquet(INTERIM / "base_submissao.parquet")

    treino = (alvo.merge(hist[[ID] + CONTRATO], on=ID).rename(columns={"data_decisao": "data_pedido"})
              .drop(columns="data_primeiro_vencimento").assign(origem="treino"))
    sub = sub.rename(columns={"data_solicitacao": "data_pedido"}).assign(origem="submissao")
    base = pd.concat([treino, sub], ignore_index=True)  # concat único: mesmas categorias nas duas bases
    X = build(base, cad, hist[[CLIENTE, "data_decisao", "status_contrato", "motivo_recusa", "valor_credito"]], venc)

    PROCESSED.mkdir(parents=True, exist_ok=True)
    X[X["origem"] == "treino"].reset_index(drop=True).to_parquet(PROCESSED / "base_modelagem.parquet", index=False)
    X[X["origem"] == "submissao"].drop(columns=[ID, TARGET, "dpd_max_janela"]).reset_index(drop=True).to_parquet(
        PROCESSED / "base_submissao.parquet", index=False)
    print(X.groupby("origem").size(), len(feature_names(X)), "features")
    print(X[feature_names(X)].isna().mean().sort_values(ascending=False).head(10).round(3))


if __name__ == "__main__":
    main()
