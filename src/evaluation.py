"""Calibração (Platt na validação), avaliação única no TESTE, explicabilidade, estabilidade e equidade."""
import json

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from src.config import CLIENTE, FIGURES, ID, INTERIM, MODELS, PROCESSED, REPORTS, TARGET
from src.metrics import psi, summary
from src.train import load_train
from src.scorecard import pd_to_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

AZUL, LARANJA, TINTA, TINTA2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TINTA2,
                     "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.titlecolor": TINTA, "font.size": 10,
                     "lines.linewidth": 2, "figure.dpi": 110, "savefig.bbox": "tight"})


def load_model():
    model = lgb.Booster(model_file=str(MODELS / "lgbm.txt"))
    cal = json.loads((MODELS / "calibracao.json").read_text())
    return model, cal, json.loads((MODELS / "features.json").read_text(encoding="utf-8"))


def prever_pd(model, cal: dict, X: pd.DataFrame) -> np.ndarray:
    """PD calibrada = sigmoide(a * log-odds do LightGBM + b)."""
    raw = model.predict(X, raw_score=True)
    return 1 / (1 + np.exp(-(cal["a"] * raw + cal["b"])))


def _fig_roc_calibracao(y, p, p_bruto):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, color=AZUL, label="LightGBM calibrado")
    ax[0].plot([0, 1], [0, 1], color=TINTA2, lw=1, ls="--", label="Aleatório")
    ax[0].set(title="Curva ROC (teste)", xlabel="Taxa de falsos positivos", ylabel="Taxa de verdadeiros positivos")
    ax[0].legend(frameon=False)
    for prob, cor, nome in [(p_bruto, LARANJA, "Antes da calibração"), (p, AZUL, "Depois (Platt)")]:
        d = pd.DataFrame({"p": prob, "y": y}).assign(dec=lambda x: pd.qcut(x["p"], 10, labels=False, duplicates="drop"))
        g = d.groupby("dec").mean()
        ax[1].plot(g["p"], g["y"], marker="o", ms=6, color=cor, label=nome)
    lim = max(g["p"].max(), g["y"].max()) * 1.05
    ax[1].plot([0, lim], [0, lim], color=TINTA2, lw=1, ls="--", label="Calibração perfeita")
    ax[1].set(title="Calibração por decil (teste)", xlabel="PD prevista média", ylabel="Taxa de maus observada")
    ax[1].legend(frameon=False)
    fig.savefig(FIGURES / "04_roc_calibracao.png")
    plt.close(fig)


def _fig_score(y, p):
    s = pd_to_score(p)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(s.min(), s.max(), 40)
    ax.hist(s[y == 0], bins=bins, density=True, alpha=0.6, color=AZUL, label="Bons", edgecolor="white", linewidth=0.5)
    ax.hist(s[y == 1], bins=bins, density=True, alpha=0.6, color=LARANJA, label="Maus", edgecolor="white", linewidth=0.5)
    ax.set(title="Distribuição do score por classe (teste)", xlabel="Score (0–1000, maior = menos risco)", ylabel="Densidade")
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "04_score_distribuicao.png")
    plt.close(fig)


def _fig_shap(contrib: pd.DataFrame) -> pd.Series:
    imp = contrib.abs().mean().sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(imp.index, imp.values, color=AZUL, height=0.6)
    ax.set(title="Importância global: média |SHAP| (teste)", xlabel="Impacto médio no log-odds de inadimplência")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIGURES / "04_shap_global.png")
    plt.close(fig)
    return imp[::-1]


def main():
    df, _ = load_train()
    model = lgb.Booster(model_file=str(MODELS / "lgbm.txt"))
    feats = json.loads((MODELS / "features.json").read_text(encoding="utf-8"))
    val, te = df[df["split"] == "validacao"], df[df["split"] == "teste"]

    # o modelo final viu a validação: a calibração usa as previsões fora da amostra (OOF) dela
    raw_val = val[[ID]].merge(pd.read_parquet(MODELS / "oof_treino_validacao.parquet"), on=ID)["raw_oof"].to_numpy()
    lr = LogisticRegression(C=1e6).fit(raw_val.reshape(-1, 1), val[TARGET])
    cal = {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    (MODELS / "calibracao.json").write_text(json.dumps(cal))

    p_val = 1 / (1 + np.exp(-(cal["a"] * raw_val + cal["b"])))
    p_te, p_te_bruto = prever_pd(model, cal, te[feats]), model.predict(te[feats])
    selecao = lgb.Booster(model_file=str(MODELS / "lgbm_treino.txt"))
    res = {"calibracao": cal, "validacao": summary(val[TARGET], p_val), "teste": summary(te[TARGET], p_te),
           "teste_sem_calibracao": summary(te[TARGET], p_te_bruto),
           "teste_modelo_so_treino": summary(te[TARGET], selecao.predict(te[feats]))}  # ganho do retreino com a validação

    FIGURES.mkdir(parents=True, exist_ok=True)
    _fig_roc_calibracao(te[TARGET].to_numpy(), p_te, p_te_bruto)
    _fig_score(te[TARGET].to_numpy(), p_te)
    contrib = pd.DataFrame(model.predict(te[feats], pred_contrib=True)[:, :-1], columns=feats)
    res["shap_top15"] = _fig_shap(contrib).round(4).to_dict()

    # estabilidade: a população a ser escorada (submissão) parece com a de desenvolvimento?
    sub = pd.read_parquet(PROCESSED / "base_submissao.parquet")
    p_sub = prever_pd(model, cal, sub[feats])
    tr = df[df["split"] == "treino"]
    num = [f for f in feats if pd.api.types.is_numeric_dtype(df[f])]
    res["psi_pd_teste_vs_submissao"] = psi(p_te, p_sub)
    res["psi_features_treino_vs_submissao"] = dict(sorted(
        ((f, round(psi(tr[f], sub[f]), 4)) for f in num), key=lambda kv: -kv[1])[:10])
    res["pd_media_submissao"] = float(p_sub.mean())

    # equidade: sexo fora do modelo, mas o modelo é igualmente bom e calibrado para os dois grupos?
    sexo = pd.read_parquet(INTERIM / "base_cadastral.parquet").set_index(CLIENTE)["sexo"]
    t = te[[ID, CLIENTE, TARGET]].assign(pd=p_te, sexo=te[CLIENTE].map(sexo))
    res["equidade_sexo_teste"] = {k: {"n": len(g), "taxa_mau": float(g[TARGET].mean()), "pd_media": float(g["pd"].mean()),
                                      "auc": summary(g[TARGET], g["pd"])["auc"]} for k, g in t.groupby("sexo")}

    pd.concat([val[[ID, CLIENTE, TARGET, "split", "valor_credito"]].assign(pd=p_val),
               te[[ID, CLIENTE, TARGET, "split", "valor_credito"]].assign(pd=p_te)]).to_parquet(
        MODELS / "preds_validacao_teste.parquet", index=False)
    (REPORTS / "04_avaliacao.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
