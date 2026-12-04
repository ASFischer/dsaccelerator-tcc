"""Tratamento das 4 bases brutas (dados/ -> data/interim) com cada correção contada em reports/01_qualidade_dados.json."""
import json
import unicodedata

import numpy as np
import pandas as pd

from src.config import CLIENTE, DATA_REF, INTERIM, RAW, REPORTS

NULOS = {"nao informado"}  # texto que significa ausência
RENDA_MAX = 5e6  # há um salto de 2,25 mi para 5,1 mi: acima disso é erro de digitação
SIM_NAO = {"Sim": 1.0, "Não": 0.0}


def load(nome: str) -> pd.DataFrame:
    return pd.read_parquet(RAW / f"{nome}.parquet")


def _chave(x: str) -> str:
    x = unicodedata.normalize("NFKD", x).encode("ascii", "ignore").decode()
    return " ".join(x.lower().replace("-", " ").split())


def norm_cat(s: pd.Series) -> pd.Series:
    """Unifica grafias (acento, caixa, espaços, hífen) na forma mais frequente; 'Não informado' vira nulo."""
    s = s.str.strip()
    chave = s.map(_chave, na_action="ignore")
    canonica = s.groupby(chave, sort=False).agg(lambda x: x.value_counts().index[0])
    return chave.map(canonica).where(~chave.isin(NULOS))


def parse_data(s: pd.Series) -> pd.Series:
    """Aceita AAAA-MM-DD e DD/MM/AAAA; data impossível (31/02, mês 13) vira nulo."""
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce").fillna(pd.to_datetime(s, format="%d/%m/%Y", errors="coerce"))


def parse_hora(s: pd.Series) -> pd.Series:
    h = pd.to_numeric(s.str.split(":").str[0], errors="coerce")
    return h.where(h.between(0, 23))


def parse_renda(s: pd.Series) -> pd.Series:
    """'R$ 90.000,00' -> 90000.0; texto, <= 0 ou acima de RENDA_MAX viram nulo."""
    x = s.str.replace("R$", "", regex=False).str.strip().str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    x = pd.to_numeric(x, errors="coerce")
    return x.where((x > 0) & (x <= RENDA_MAX))


def corrige_escala(credito: pd.Series, bem: pd.Series) -> pd.Series:
    """Crédito > 20x o valor do bem é erro de escala (centavos): o normal é até ~1,5x e os erros ficam em ~100x."""
    return credito.where(~(credito > 20 * bem), credito / 100)


def _cats(df: pd.DataFrame, colunas) -> pd.DataFrame:
    return df.assign(**{c: norm_cat(df[c]) for c in colunas})


def _para_nulo(df: pd.DataFrame, col: str, mascara: pd.Series, log: dict, chave: str):
    log[chave] = int(mascara.sum())
    df.loc[mascara, col] = np.nan


def main():
    log = {}

    cad = load("base_cadastral")
    log["cadastral_ids_duplicados_removidos"] = int(cad[CLIENTE].duplicated().sum())
    cad = cad.drop_duplicates(CLIENTE).reset_index(drop=True)  # as cópias perturbadas estão no fim do arquivo
    cad = _cats(cad, ["sexo", "tipo_renda", "ocupacao", "tipo_organizacao", "nivel_educacao", "estado_civil",
                      "tipo_moradia", "possui_carro", "possui_imovel"])
    cad["possui_carro"], cad["possui_imovel"] = cad["possui_carro"].map(SIM_NAO), cad["possui_imovel"].map(SIM_NAO)
    cad["renda_anual"] = parse_renda(cad["renda_anual"])
    log["renda_invalida_para_nulo"] = int(cad["renda_anual"].isna().sum())
    nasc = parse_data(cad["data_nascimento"])
    cad["data_nascimento"] = nasc.where(nasc.dt.year.between(1920, 2007))  # 1901, 2012 e 2030 são impossíveis
    log["nascimento_invalido_para_nulo"] = int(cad["data_nascimento"].isna().sum())
    _para_nulo(cad, "qtd_membros_familia", cad["qtd_membros_familia"] < cad["qtd_filhos"] + 1, log,
               "membros_familia_incoerente_para_nulo")

    sub = load("base_submissao")
    log["submissao_ids_duplicados_removidos"] = int(sub[CLIENTE].duplicated().sum())
    sub = _cats(sub.drop_duplicates(CLIENTE).reset_index(drop=True), ["tipo_contrato", "dia_semana_solicitacao"])
    data = parse_data(sub["data_solicitacao"])
    log["submissao_data_invalida"] = int(data.isna().sum())
    sub["data_solicitacao"] = data.fillna(data.min())  # a data mais antiga não "vê" o futuro
    sub["hora_solicitacao"] = parse_hora(sub["hora_solicitacao"])
    log["submissao_hora_invalida"] = int(sub["hora_solicitacao"].isna().sum())
    corrigido = corrige_escala(sub["valor_credito"], sub["valor_bem"])
    log["submissao_credito_escala_corrigida"] = int((corrigido != sub["valor_credito"]).sum())
    sub["valor_credito"] = corrigido
    _para_nulo(sub, "valor_parcela", sub["valor_parcela"] == 0, log, "submissao_parcela_zero_para_nulo")

    hist = _cats(load("historico_emprestimos"), ["tipo_contrato", "status_contrato", "motivo_recusa", "dia_semana_solicitacao"])
    for c in ["data_decisao", "data_primeiro_vencimento"]:
        hist[c] = parse_data(hist[c])
    hist["hora_solicitacao"] = parse_hora(hist["hora_solicitacao"])
    _para_nulo(hist, "valor_bem", hist["valor_bem"] == 0, log, "historico_valor_bem_zero_para_nulo")
    _para_nulo(hist, "valor_parcela", hist["valor_parcela"] == 0, log, "historico_valor_parcela_zero_para_nulo")
    inv = (hist["status_contrato"] == "Aprovado") & (hist["data_decisao"] > hist["data_primeiro_vencimento"])
    log["historico_decisao_apos_1o_vencimento_reconstruida"] = int(inv.sum())
    hist.loc[inv, "data_decisao"] = hist.loc[inv, "data_primeiro_vencimento"] - pd.Timedelta(days=30)  # mediana do intervalo
    _para_nulo(hist, "data_decisao", hist["data_decisao"] > DATA_REF, log, "historico_decisao_futura_para_nulo")
    log["historico_contratos"] = len(hist)

    parc = load("historico_parcelas")
    log["parcelas_linhas_duplicadas_removidas"] = int(parc.duplicated().sum())
    parc = parc.drop_duplicates().reset_index(drop=True)
    for c in ["data_prevista_pagamento", "data_real_pagamento"]:
        parc[c] = parse_data(parc[c])

    INTERIM.mkdir(parents=True, exist_ok=True)
    for nome, df in [("base_cadastral", cad), ("base_submissao", sub), ("historico_emprestimos", hist), ("historico_parcelas", parc)]:
        df.to_parquet(INTERIM / f"{nome}.parquet", index=False)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "01_qualidade_dados.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(log, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
