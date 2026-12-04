"""Política de crédito: cutoff pelo lucro na validação, simulação no teste e decisões para a base_submissao."""
import json

import numpy as np
import pandas as pd

from src.config import CLIENTE, FIGURES, GANHO_BOM, LGD, MODELS, PROCESSED, REPORTS, TARGET
from src.evaluation.final import AZUL, LARANJA, TINTA2, load_model, plt, prever_pd
from src.policy.scorecard import BANDAS_PD, DECISAO, bandas, lucro, pd_to_score, spread_risco

CUTOFFS = np.round(np.arange(BANDAS_PD[-1] + 0.005, 0.5, 0.005), 3)


def curva_lucro(d: pd.DataFrame, ganho: float, lgd: float) -> pd.DataFrame:
    base = lucro(d[TARGET], d["pd"], d["valor_credito"], 1.0, ganho, lgd)  # aprovar todos
    return pd.DataFrame([{"cutoff": c, "aprovacao": float((d["pd"] <= c).mean()),
                          "lucro_vs_aprovar_todos": (lucro(d[TARGET], d["pd"], d["valor_credito"], c, ganho, lgd) - base) / abs(base)}
                         for c in CUTOFFS])


def simular(d: pd.DataFrame, cutoff: float) -> dict:
    aprov = d["pd"] <= cutoff
    base = lucro(d[TARGET], d["pd"], d["valor_credito"], 1.0, GANHO_BOM, LGD)
    pol = lucro(d[TARGET], d["pd"], d["valor_credito"], cutoff, GANHO_BOM, LGD)
    return {"taxa_aprovacao": float(aprov.mean()), "taxa_mau_base": float(d[TARGET].mean()),
            "taxa_mau_aprovados": float(d.loc[aprov, TARGET].mean()), "taxa_mau_recusados": float(d.loc[~aprov, TARGET].mean()),
            "maus_barrados": float((~aprov)[d[TARGET] == 1].mean()), "bons_perdidos": float((~aprov)[d[TARGET] == 0].mean()),
            "lucro_aprovar_todos": base, "lucro_politica": pol, "ganho_vs_aprovar_todos": (pol - base) / abs(base)}


def tabela_faixas(d: pd.DataFrame, cutoff: float) -> pd.DataFrame:
    d = d.assign(faixa=bandas(d["pd"], cutoff))
    t = d.groupby("faixa").agg(pct_carteira=("pd", "size"), pd_media=("pd", "mean"), taxa_mau_observada=(TARGET, "mean"),
                               score_min=("pd", lambda p: pd_to_score(p.max())), score_max=("pd", lambda p: pd_to_score(p.min())))
    t["pct_carteira"] /= len(d)
    t["spread_risco_min"] = spread_risco(t["pd_media"], LGD)
    t["decisao"] = t.index.map(DECISAO)
    return t


def motivos(model, X: pd.DataFrame, feats: list[str], k: int = 3) -> pd.DataFrame:
    """As k variáveis que mais AUMENTARAM o risco do cliente (contribuições SHAP nativas do LightGBM)."""
    c = model.predict(X[feats], pred_contrib=True)[:, :-1]
    top = np.argsort(-c, axis=1)[:, :k]
    nomes = np.array(feats)[top]
    nomes[np.take_along_axis(c, top, axis=1) <= 0] = ""
    return pd.DataFrame(nomes, columns=[f"motivo_{i + 1}" for i in range(k)], index=X.index)


def _figuras(curva: pd.DataFrame, cutoff: float, faixas: pd.DataFrame):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(curva["cutoff"], 100 * curva["lucro_vs_aprovar_todos"], color=AZUL)
    ax[0].axvline(cutoff, color=LARANJA, lw=1.2, ls="--", label=f"Cutoff escolhido: PD {cutoff:.1%}")
    ax[0].set(title="Lucro x cutoff (validação)", xlabel="Cutoff de PD (recusa acima)", ylabel="Lucro vs aprovar todos (%)")
    ax[0].legend(frameon=False)
    ax[1].plot(curva["cutoff"], 100 * curva["aprovacao"], color=AZUL)
    ax[1].axvline(cutoff, color=LARANJA, lw=1.2, ls="--")
    ax[1].set(title="Taxa de aprovação x cutoff (validação)", xlabel="Cutoff de PD (recusa acima)", ylabel="Aprovação (%)")
    fig.savefig(FIGURES / "05_lucro_cutoff.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(faixas))
    ax.bar(x - 0.2, 100 * faixas["pd_media"], 0.38, color=AZUL, label="PD prevista média")
    ax.bar(x + 0.2, 100 * faixas["taxa_mau_observada"], 0.38, color=LARANJA, label="Inadimplência observada")
    ax.set_xticks(x, [f"{f}\n{faixas.loc[f, 'decisao']}" for f in faixas.index])
    ax.set(title="Faixas de risco no teste", ylabel="%")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "05_faixas_teste.png")
    plt.close(fig)


def main():
    preds = pd.read_parquet(MODELS / "preds_validacao_teste.parquet")
    val, te = preds[preds["split"] == "validacao"], preds[preds["split"] == "teste"]

    curva = curva_lucro(val, GANHO_BOM, LGD)
    cutoff = float(curva.loc[curva["lucro_vs_aprovar_todos"].idxmax(), "cutoff"])
    curva.to_csv(REPORTS / "05_curva_lucro_validacao.csv", index=False)
    faixas = tabela_faixas(te, cutoff)
    _figuras(curva, cutoff, faixas)

    sens = [{"lgd": lgd, "ganho": g, "cutoff_otimo": float(c.loc[c["lucro_vs_aprovar_todos"].idxmax(), "cutoff"]),
             "equilibrio_teorico": g / (g + lgd)}
            for lgd in (0.35, 0.45, 0.60) for g in (0.05, 0.10, 0.15) for c in [curva_lucro(val, g, lgd)]]

    # decisões para a base_submissao
    model, cal, feats = load_model()
    sub = pd.read_parquet(PROCESSED / "base_submissao.parquet")
    p = prever_pd(model, cal, sub[feats])
    faixa = bandas(p, cutoff)
    out = pd.concat([pd.DataFrame({CLIENTE: sub[CLIENTE], "pd": p.round(5), "score": pd_to_score(p).round().astype(int),
                                   "faixa": faixa, "decisao": pd.Series(faixa).map(DECISAO),
                                   "spread_risco_min": spread_risco(p, LGD).round(4)}), motivos(model, sub, feats)], axis=1)
    out.to_csv(REPORTS / "previsoes_submissao.csv", index=False, encoding="utf-8-sig")

    res = {"premissas": {"ganho_bom": GANHO_BOM, "lgd": LGD, "equilibrio_teorico": GANHO_BOM / (GANHO_BOM + LGD)},
           "cutoff_pd": cutoff, "cutoff_score": float(pd_to_score(cutoff)), "validacao": simular(val, cutoff),
           "teste": simular(te, cutoff),
           "cenarios_teste": {c: simular(te, c) for c in (0.105, 0.125, 0.15, cutoff, 0.25)},  # trade-off para o comitê
           "faixas_teste": faixas.round(4).reset_index().to_dict("records"),
           "sensibilidade": sens, "submissao_decisoes": out["decisao"].value_counts(normalize=True).round(4).to_dict(),
           "submissao_faixas": out["faixa"].value_counts(normalize=True).sort_index().round(4).to_dict()}
    (REPORTS / "05_politica.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
