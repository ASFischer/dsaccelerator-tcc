"""Variável alvo: mau = atraso >= DPD_MAU dias em parcela que vence nos JANELA_MESES primeiros meses do contrato."""
import pandas as pd

from src.config import CLIENTE, DATA_REF, DPD_MAU, ID, INTERIM, JANELA_MESES, TARGET


def parcelas_por_vencimento(parc: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por parcela (contrato, número, versão): soma os pagamentos parciais; pagamento = último pagamento."""
    return (parc.groupby([ID, CLIENTE, "numero_parcela", "versao_parcela"], as_index=False)
            .agg(vencimento=("data_prevista_pagamento", "first"), pagamento=("data_real_pagamento", "max"),
                 esperado=("valor_previsto_parcela", "max"), pago=("valor_pago_parcela", "sum")))


def dpd(v: pd.DataFrame, ate) -> pd.Series:
    """Dias de atraso vistos em `ate`: o pagamento feito depois de `ate` (ou nunca feito) conta como em aberto até `ate`."""
    fim = v["pagamento"].where(v["pagamento"] <= ate, ate)
    return (fim - v["vencimento"]).dt.days.clip(lower=0)


def build_target(hist: pd.DataFrame, venc: pd.DataFrame) -> pd.DataFrame:
    """Contratos aprovados e maduros (janela + DPD_MAU dias antes de DATA_REF) com parcelas na janela."""
    ap = hist.loc[hist["status_contrato"] == "Aprovado", [ID, CLIENTE, "data_decisao", "data_primeiro_vencimento"]]
    fim_janela = ap["data_primeiro_vencimento"] + pd.DateOffset(months=JANELA_MESES)
    ap = ap[fim_janela + pd.Timedelta(days=DPD_MAU) <= DATA_REF].assign(fim_janela=fim_janela)
    v = venc[[ID, "vencimento", "pagamento"]].merge(ap, on=ID)
    v = v[v["vencimento"] < v["fim_janela"]]
    pior = dpd(v, DATA_REF).groupby(v[ID]).max().rename("dpd_max_janela")
    alvo = ap.drop(columns="fim_janela").merge(pior, left_on=ID, right_index=True)  # sem parcela na janela = sem desempenho
    return alvo.assign(**{TARGET: (alvo["dpd_max_janela"] >= DPD_MAU).astype(int)}).reset_index(drop=True)


def main():
    hist = pd.read_parquet(INTERIM / "historico_emprestimos.parquet")
    venc = parcelas_por_vencimento(pd.read_parquet(INTERIM / "historico_parcelas.parquet"))
    alvo = build_target(hist, venc)
    alvo.to_parquet(INTERIM / "alvo.parquet", index=False)
    print(f"{len(alvo):,} contratos | taxa de maus = {alvo[TARGET].mean():.2%}")
    print(alvo.groupby(alvo["data_decisao"].dt.year)[TARGET].agg(["size", "mean"]).round(4))


if __name__ == "__main__":
    main()
