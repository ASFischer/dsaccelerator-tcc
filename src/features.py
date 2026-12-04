"""Target de inadimplência e montagem da base de modelagem (regras em docs/PLANO.md e docs/DECISOES.md)."""
import numpy as np
import pandas as pd

from config import (DATA_CORTE_TREINO, DATA_CORTE_VALID, DATA_INICIO_TREINO, DPD_ATRASO_HIST, DPD_TARGET,
                    JANELA_HIST_MESES, N_PARCELAS_JANELA, TOL_QUITACAO)

K = ["id_contrato", "numero_parcela"]


def consolidar_parcelas(par: pd.DataFrame, puladas: bool = True) -> pd.DataFrame:
    """1 linha por (contrato, parcela): cliente, vencimento, previsto, pago, quitada e data de conclusão.

    - previsto = soma dos previstos das versões (a parcela é fracionada entre versões);
    - pago = pago da versão com mais pagamento (o pago se repete em cada versão), somando parciais;
    - conclusão = data do pagamento que completa o previsto, nas linhas dessa versão;
    - `pulada` = não quitada, mas com parcela posterior quitada no mesmo contrato (falha de registro). Com
      `puladas=True` ela recebe o mesmo atraso da 1ª parcela posterior quitada (`quitada` não muda).
    """
    v = par.groupby(K + ["versao_parcela"], as_index=False).agg(
        prev_v=("valor_previsto_parcela", "max"), pago_v=("valor_pago_parcela", "sum"),
        venc=("data_prevista_pagamento", "min"))
    v = v.sort_values(K + ["pago_v", "versao_parcela"], ascending=[True, True, False, True])
    escolhida = v.drop_duplicates(K)[K + ["versao_parcela", "pago_v"]].rename(
        columns={"versao_parcela": "versao_pago", "pago_v": "pago"})
    out = v.groupby(K, as_index=False).agg(previsto=("prev_v", "sum"), venc=("venc", "min")).merge(escolhida, on=K)
    out["quitada"] = out.pago >= out.previsto - TOL_QUITACAO

    r = par.merge(out[K + ["versao_pago", "previsto"]], on=K)
    r = r[r.versao_parcela == r.versao_pago].sort_values(K + ["data_real_pagamento"])
    r["acum"] = r.groupby(K).valor_pago_parcela.cumsum()
    concl = (r[r.acum >= r.previsto - TOL_QUITACAO].groupby(K).data_real_pagamento.min()
             .rename("data_conclusao").reset_index())
    out = out.merge(concl, on=K, how="left")
    out["data_conclusao"] = out.data_conclusao.where(out.quitada).fillna(out.venc.where(out.quitada))
    # `out` já vem ordenado por (contrato, parcela): o bfill pega a próxima parcela quitada do contrato
    seguinte = (out.data_conclusao - out.venc).where(out.quitada).groupby(out.id_contrato).bfill()
    out["pulada"] = ~out.quitada & seguinte.notna()
    if puladas:
        out["data_conclusao"] = out.data_conclusao.where(~out.pulada, out.venc + seguinte)
    # o cliente acompanha a parcela porque o histórico (historico_cliente) é por cliente, não por contrato
    return out.merge(par[["id_contrato", "id_cliente"]].drop_duplicates("id_contrato"), on="id_contrato", how="left")


def _somar_meses(datas: pd.Series, meses: pd.Series) -> np.ndarray:
    """`datas` + `meses` de calendário, vetorizado; dia inexistente vira o último do mês (31/01 + 1 -> fim de fevereiro)."""
    d = datas.values.astype("datetime64[D]")
    mes = d.astype("datetime64[M]")
    dia = d - mes.astype("datetime64[D]")                      # dias desde o dia 1
    novo = mes + meses.values.astype("timedelta64[M]")
    um_mes, um_dia = np.timedelta64(1, "M"), np.timedelta64(1, "D")
    ultimo = (novo + um_mes).astype("datetime64[D]") - novo.astype("datetime64[D]") - um_dia
    return novo.astype("datetime64[D]") + np.minimum(dia, ultimo)


def construir_target(parcelas: pd.DataFrame, aprovados: pd.DataFrame, obs: pd.Timestamp,
                     n: int = N_PARCELAS_JANELA) -> pd.DataFrame:
    """1 linha por contrato aprovado: `dpd_max`, `data_performance`, `target` (NaN se fora) e `motivo_fora`.

    Linha do tempo de um contrato: decisão -> janela das k primeiras parcelas -> data de performance.
    - k = min(n, parcelas planejadas); prazo 0 ou nulo conta como não informado (k = n);
    - data de performance = vencimento da k-ésima parcela + 31 dias (DPD_TARGET + 1);
    - o atraso de cada parcela é medido só até a data de performance: nada posterior entra no target;
    - target = 1 se alguma parcela da janela passa de 30 dias de atraso;
    - parcelas faltando (quitação antecipada, acordo curto): vale o atraso das que existem.

    `parcelas` é a saída de `consolidar_parcelas`. Nos imaturos, `dpd_max` é o atraso observado até `obs`
    (usado só no indicador precoce do nb04).
    """
    c = aprovados[["id_contrato", "data_decisao", "qtd_parcelas_planejadas"]].copy()
    # prazo 0 aparece em ~7 mil contratos que têm parcelas: é "não informado", não "sem janela"
    planejadas = c.qtd_parcelas_planejadas
    c["k"] = planejadas.where(planejadas > 0, n).clip(upper=n).astype(int)

    # parcelas da janela de cada contrato
    p = parcelas.merge(c[["id_contrato", "k"]], on="id_contrato")
    p = p[p.numero_parcela <= p.k]
    g = p.groupby("id_contrato").venc.agg(venc1="min", venc_max="max")
    c = c.merge(g, on="id_contrato", how="left")

    # data de performance: a esperada pelo calendário ou a do arquivo, a que for mais tarde
    tem = c.venc1.notna()
    perf = pd.Series(pd.NaT, index=c.index, dtype="datetime64[ns]")
    esperado = pd.Series(_somar_meses(c.venc1[tem], c.k[tem] - 1), index=c.index[tem])
    perf[tem] = np.maximum(esperado.astype("datetime64[ns]"), c.venc_max[tem].astype("datetime64[ns]"))
    c["data_performance"] = perf + pd.Timedelta(days=DPD_TARGET + 1)

    # atraso de cada parcela, cortado na data de performance (ou na observação, se ela ainda não chegou)
    corte = p.id_contrato.map(c.set_index("id_contrato").data_performance.clip(upper=obs))
    fim = p.data_conclusao.where(p.data_conclusao <= corte, corte)
    c["dpd_max"] = c.id_contrato.map((fim - p.venc).dt.days.groupby(p.id_contrato).max())

    c["motivo_fora"] = np.select([~tem, c.venc1 < c.data_decisao, c.data_performance > obs],
                                 ["sem parcelas", "data inconsistente", "imaturo"], "")
    c["motivo_fora"] = c.motivo_fora.replace("", np.nan)
    c["target"] = (c.dpd_max > DPD_TARGET).astype(float).where(c.motivo_fora.isna())
    return c[["id_contrato", "dpd_max", "data_performance", "target", "motivo_fora"]]


# --- histórico de atrasos do cliente: só o que se sabia no momento da previsão ------------------
HIST = ["faixa_atraso_recente", "qtd_atrasos_anteriores"]
FAIXAS_ATRASO = ["sem_historico", "sem_atraso", "ate_30", "ate_60", "ate_90", "acima_90"]
FAIXAS_ALERTA = ["ate_60", "ate_90", "acima_90"]  # parcela em aberto há mais de 30 dias


def historico_cliente(parcelas: pd.DataFrame, momentos: pd.DataFrame, mais_antiga: bool = False,
                      janela_meses: int | None = JANELA_HIST_MESES) -> pd.DataFrame:
    """Devolve `momentos` (`id_cliente`, `data_ref`, ...) com as duas variáveis de `HIST`.

    - `faixa_atraso_recente`: atraso vigente. Entre as parcelas vencidas há mais de 5 dias e ainda
      não pagas em `data_ref`, vale a de vencimento mais recente; a faixa é `data_ref - vencimento`.
      Nenhuma em aberto -> `sem_atraso`; nenhuma parcela vencida antes de `data_ref` -> `sem_historico`.
    - `qtd_atrasos_anteriores`: parcelas já conhecidas como atrasadas (> 5 dias), pagas ou não,
      menos a que define a faixa.

    Point-in-time: só entram parcelas com vencimento anterior a `data_ref`, e pagamento feito em
    `data_ref` ou depois conta como não feito. `mais_antiga=True` é usado só na sensibilidade do nb02.
    Com `janela_meses`, parcelas vencidas antes de `data_ref - janela_meses` não existem para o histórico.
    """
    m = momentos.reset_index(drop=True).copy()
    inicio = m.data_ref - pd.DateOffset(months=janela_meses) if janela_meses else pd.Series(pd.Timestamp.min, m.index)
    # vencimento mais recente anterior a data_ref: há histórico se ele existe e cai dentro da janela
    ult = pd.merge_asof(m[["id_cliente", "data_ref"]].reset_index().astype({"data_ref": "datetime64[ns]"})
                        .sort_values("data_ref"),
                        parcelas[["id_cliente", "venc"]].astype({"venc": "datetime64[ns]"}).sort_values("venc"),
                        left_on="data_ref", right_on="venc", by="id_cliente",
                        allow_exact_matches=False).set_index("index").venc.reindex(m.index)
    com_historico = ult >= inicio

    # só parcelas que um dia atrasaram (~15% da base): evita cruzar todo o histórico com cada momento
    atraso = (parcelas.data_conclusao - parcelas.venc).dt.days
    ruins = parcelas.loc[parcelas.data_conclusao.isna() | (atraso > DPD_ATRASO_HIST),
                         ["id_cliente", "venc", "data_conclusao"]]
    j = m[["id_cliente", "data_ref"]].reset_index(names="i").merge(ruins, on="id_cliente")
    j = j[((j.data_ref - j.venc).dt.days > DPD_ATRASO_HIST)  # atraso já conhecido em data_ref
          & (j.venc >= j.i.map(inicio))]

    # a parcela em aberto que define a faixa
    aberta = j[j.data_conclusao.isna() | (j.data_conclusao >= j.data_ref)]
    venc = aberta.groupby("i").venc.agg("min" if mais_antiga else "max").reindex(m.index)
    dias = (m.data_ref - venc).dt.days
    faixa = pd.cut(dias, [DPD_ATRASO_HIST, 30, 60, 90, np.inf], labels=FAIXAS_ATRASO[2:]).astype(object)

    m["faixa_atraso_recente"] = np.where(com_historico, faixa.fillna("sem_atraso"), "sem_historico")
    m["qtd_atrasos_anteriores"] = j.groupby("i").size().reindex(m.index, fill_value=0) - dias.notna().astype(int)
    return m


# --- etapa 9: mais histórico (lista à parte para a referência H não mudar) --------------------
HIST_NOVO = ["max_atraso_12m", "qtd_atrasos_12m", "meses_desde_ultimo_atraso", "pct_parcelas_em_dia",
             "qtd_contratos_anteriores", "meses_relacionamento", "qtd_recusas_anteriores", "meses_desde_ultima_recusa",
             "qtd_cancelados_anteriores", "parcela_aberta_sobre_renda"]
HIST_EMPRESTIMOS = HIST_NOVO[4:9]  # vêm dos contratos; as demais, das parcelas
# filtro de PSI treino × submissão >= 0,25 (nb02 4.3; DECISOES 9): calculadas, mas fora do modelo
REPROVADAS_PSI = ["meses_desde_ultimo_atraso", "meses_relacionamento", "qtd_cancelados_anteriores"]
DIAS_MES = 30.4375


def historico_cliente_novo(parcelas: pd.DataFrame, emp: pd.DataFrame, cad: pd.DataFrame,
                           momentos: pd.DataFrame) -> pd.DataFrame:
    """Devolve `momentos` (`id_cliente`, `data_ref`, ...) com as variáveis de `HIST_NOVO` (definições em DECISOES 9).

    Point-in-time: parcelas só entram se vencidas há mais de 5 dias em `data_ref` (pagamento em `data_ref` ou
    depois conta como não feito); contratos só com `data_decisao < data_ref`. Sem histórico: contagens de
    contratos valem 0; o resto fica nulo. `parcelas` é a saída de `consolidar_parcelas`; a parcela pulada
    conta como não paga (critério da etapa 9: não herda o atraso da seguinte).
    """
    parcelas = parcelas.assign(data_conclusao=parcelas.data_conclusao.where(~parcelas.pulada))
    m = momentos.reset_index(drop=True).copy()
    chave = m[["id_cliente", "data_ref"]].reset_index(names="i")

    j = chave.merge(parcelas[["id_cliente", "venc", "data_conclusao", "previsto"]], on="id_cliente")
    j = j[j.venc < j.data_ref]
    com_historico = pd.Series(m.index.isin(j.i), index=m.index)
    j = j[(j.data_ref - j.venc).dt.days > DPD_ATRASO_HIST]
    aberta = j.data_conclusao.isna() | (j.data_conclusao >= j.data_ref)
    dias = (j.data_conclusao.where(~aberta, j.data_ref) - j.venc).dt.days.clip(lower=0)
    atrasada = j.data_conclusao.isna() | ((j.data_conclusao - j.venc).dt.days > DPD_ATRASO_HIST)
    ano = j.venc >= j.data_ref - pd.DateOffset(months=12)
    por_momento = lambda s: s.reindex(m.index)

    m["max_atraso_12m"] = por_momento(dias[ano].groupby(j.i[ano]).max())
    m["qtd_atrasos_12m"] = por_momento((atrasada & ano).groupby(j.i).sum()).fillna(0).where(com_historico)
    ultimo = por_momento(j.venc[atrasada].groupby(j.i[atrasada]).max())
    m["meses_desde_ultimo_atraso"] = (m.data_ref - ultimo).dt.days / DIAS_MES
    m["pct_parcelas_em_dia"] = por_momento((~atrasada).groupby(j.i).mean())
    devido = por_momento(j.previsto.where(aberta, 0).groupby(j.i).sum()).fillna(0).where(com_historico)
    renda = m.id_cliente.map(cad.set_index("id_cliente").renda_anual)
    m["parcela_aberta_sobre_renda"] = devido / renda.where(renda > 0)

    c = chave.merge(emp[["id_cliente", "data_decisao", "status_contrato"]], on="id_cliente")
    c = c[c.data_decisao < c.data_ref]  # o próprio contrato e os do mesmo dia ficam fora
    for nome, status in [("qtd_contratos_anteriores", "Aprovado"), ("qtd_recusas_anteriores", "Recusado"),
                         ("qtd_cancelados_anteriores", "Cancelado")]:
        m[nome] = c.i[c.status_contrato == status].value_counts().reindex(m.index, fill_value=0)
    meses_desde = lambda datas: (m.data_ref - por_momento(datas)).dt.days / DIAS_MES
    m["meses_relacionamento"] = meses_desde(c.groupby("i").data_decisao.min())
    recusas = c[c.status_contrato == "Recusado"]
    m["meses_desde_ultima_recusa"] = meses_desde(recusas.groupby("i").data_decisao.max())
    return m


def erro_sem_historico(c: dict) -> str | None:
    """Validação da API e do app para um cliente `sem_historico`: mensagem de erro ou None."""
    ruins = ["qtd_atrasos_anteriores"] if c.get("qtd_atrasos_anteriores") else []
    ruins += [k for k in ["max_atraso_12m", "qtd_atrasos_12m", "pct_parcelas_em_dia", "parcela_aberta_sobre_renda"]
              if pd.notna(c.get(k))]
    if ruins:
        return f"faixa_atraso_recente = sem_historico exige qtd_atrasos_anteriores = 0 e vazios os demais: {ruins}"


def momentos_contratos(emp: pd.DataFrame, status: str = "Aprovado") -> pd.DataFrame:
    """Momento da previsão no histórico: a data de decisão de cada contrato com o `status`."""
    ap = emp[emp.status_contrato == status]
    return ap[["id_contrato", "id_cliente"]].assign(data_ref=ap.data_decisao)


def momentos_submissao(sub: pd.DataFrame, obs: pd.Timestamp) -> pd.DataFrame:
    """Momento da previsão na submissão: a data do pedido, limitada à observação (nula -> observação)."""
    return sub[["id_cliente"]].assign(data_ref=sub.data_solicitacao.fillna(obs).clip(upper=obs))


# --- base de modelagem: só o que se conhece na solicitação -----------------------------------
VALORES = ["valor_credito", "valor_bem", "valor_parcela"]
CONTRATO_SEM_VALOR = ["tipo_contrato", "dia_semana_solicitacao", "hora"]
CADASTRO = ["idade", "qtd_filhos", "qtd_membros_familia", "renda_anual", "tipo_renda", "ocupacao",
            "tipo_organizacao", "nivel_educacao", "estado_civil", "tipo_moradia", "possui_carro",
            "possui_imovel", "nota_regiao_cliente", "nota_regiao_cliente_cidade"]
FEATURES = {  # candidatos do nb03 (docs/DECISOES.md, etapas 7 e 9)
    "A": CONTRATO_SEM_VALOR + CADASTRO,
    "H": CONTRATO_SEM_VALOR + CADASTRO + HIST,
    "I": CONTRATO_SEM_VALOR + CADASTRO + HIST + [c for c in HIST_NOVO if c not in REPROVADAS_PSI],  # etapa 9
}
# IV < 0,02 (nb02): ficam fora só do baseline logístico
SEM_PODER_IV = ["renda_anual", "tipo_moradia", "nivel_educacao", "estado_civil", "dia_semana_solicitacao",
                "possui_imovel", "hora", "tipo_contrato", "possui_carro"]
CATEGORICAS = ["tipo_contrato", "dia_semana_solicitacao", "tipo_renda", "ocupacao", "tipo_organizacao",
               "nivel_educacao", "estado_civil", "tipo_moradia", "possui_carro", "possui_imovel",
               "faixa_atraso_recente"]


def _features(contratos: pd.DataFrame, cad: pd.DataFrame, data_ref: pd.Series) -> pd.DataFrame:
    """Colunas do contrato + cadastro + idade na `data_ref`."""
    f = contratos.reset_index(drop=True).copy()
    f["hora"] = pd.to_datetime(f.hora_solicitacao, format="%H:%M:%S", errors="coerce").dt.hour
    f = f.merge(cad, on="id_cliente", how="left", validate="m:1")
    idade = (pd.Series(data_ref).reset_index(drop=True) - f.data_nascimento).dt.days / 365.25
    f["idade"] = idade.where(idade.between(18, 100))  # fora disso é erro de data_nascimento
    return f


def base_modelagem(emp: pd.DataFrame, cad: pd.DataFrame, alvo: pd.DataFrame, hist: pd.DataFrame,
                   so_maduros: bool = True) -> pd.DataFrame:
    """Contratos aprovados com target, `safra` (mês da decisão), cadastro e histórico.

    `hist` = `historico_cliente(parcelas, momentos_contratos(emp))`. `so_maduros=False` mantém os
    contratos sem target (indicador precoce do nb04).
    """
    ap = emp[emp.status_contrato == "Aprovado"].reset_index(drop=True)
    f = _features(ap, cad, ap.data_decisao)
    f["safra"] = f.data_decisao.dt.to_period("M").dt.to_timestamp()
    f = f.merge(alvo, on="id_contrato", validate="1:1").merge(
        hist[["id_contrato"] + HIST + [c for c in HIST_NOVO if c in hist]], on="id_contrato", validate="1:1")
    return f[f.target.notna()].reset_index(drop=True) if so_maduros else f


def base_submissao(sub: pd.DataFrame, cad: pd.DataFrame, obs: pd.Timestamp, hist: pd.DataFrame) -> pd.DataFrame:
    """Features da submissão; `hist` = `historico_cliente(parcelas, momentos_submissao(sub, obs))`."""
    f = _features(sub, cad, momentos_submissao(sub, obs).data_ref)
    cols = ["id_cliente"] + HIST + [c for c in HIST_NOVO if c in hist]
    return f.merge(hist[cols], on="id_cliente", how="left", validate="1:1")


def separar_oot(data_decisao: pd.Series, inicio: str | None = DATA_INICIO_TREINO) -> pd.Series:
    """Rótulo 'treino' / 'valid' / 'teste' pela data de decisão; antes de `inicio`, 'fora' (cortes no config)."""
    assert data_decisao.notna().all(), "data_decisao nula: o contrato cairia no teste sem aviso"
    antes = data_decisao < inicio if inicio else np.zeros(len(data_decisao), bool)
    return pd.Series(np.select([antes, data_decisao <= DATA_CORTE_TREINO, data_decisao <= DATA_CORTE_VALID],
                               ["fora", "treino", "valid"], "teste"), index=data_decisao.index)
