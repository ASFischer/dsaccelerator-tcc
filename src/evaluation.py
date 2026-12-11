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


def _fig_ks(y, p):
    """Distribuições acumuladas de bons e maus por score; o KS é a maior distância vertical."""
    s = pd_to_score(p)
    grade = np.sort(np.unique(s))
    cum_maus = np.searchsorted(np.sort(s[y == 1]), grade, side="right") / (y == 1).sum()
    cum_bons = np.searchsorted(np.sort(s[y == 0]), grade, side="right") / (y == 0).sum()
    i = np.argmax(cum_maus - cum_bons)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grade, cum_maus, color=LARANJA, label="Maus")
    ax.plot(grade, cum_bons, color=AZUL, label="Bons")
    ax.vlines(grade[i], cum_bons[i], cum_maus[i], color=TINTA, lw=1.2, ls="--")
    ax.annotate(f"KS = {cum_maus[i] - cum_bons[i]:.3f}\nscore {grade[i]:.0f}", (grade[i], (cum_maus[i] + cum_bons[i]) / 2),
                xytext=(10, 0), textcoords="offset points", color=TINTA, va="center")
    ax.set(title="Curva KS (teste)", xlabel="Score (0–1000)", ylabel="% acumulado da classe")
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "04_ks.png")
    plt.close(fig)


def _fig_ordenacao(y, p) -> list[dict]:
    """Taxa de maus por decil de PD e curva de captura de maus (ganho)."""
    d = pd.DataFrame({"p": p, "y": y}).assign(dec=lambda x: pd.qcut(x["p"].rank(method="first"), 10, labels=range(1, 11)))
    g = d.groupby("dec", observed=True).agg(n=("y", "size"), maus=("y", "sum"), taxa_mau=("y", "mean"), pd_media=("p", "mean"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].bar(g.index.astype(int), g["taxa_mau"], color=AZUL, width=0.7, label="Taxa de maus observada")
    ax[0].plot(g.index.astype(int), g["pd_media"], color=LARANJA, marker="o", ms=5, label="PD média prevista")
    ax[0].axhline(y.mean(), color=TINTA2, lw=1, ls="--", label=f"Média geral ({y.mean():.1%})")
    ax[0].set(title="Taxa de maus por decil de PD (teste)", xlabel="Decil de PD (1 = menor risco)", ylabel="Taxa de maus",
              xticks=range(1, 11))
    ax[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[0].legend(frameon=False)
    ordem = np.argsort(-p)
    pop = np.arange(1, len(y) + 1) / len(y)
    captura = np.cumsum(y[ordem]) / y.sum()
    ax[1].plot(pop, captura, color=AZUL, label="Modelo")
    ax[1].plot([0, 1], [0, 1], color=TINTA2, lw=1, ls="--", label="Aleatório")
    for q in (0.1, 0.2, 0.3):
        c = captura[int(q * len(y)) - 1]
        ax[1].plot(q, c, "o", color=LARANJA, ms=5)
        ax[1].annotate(f"{c:.0%}", (q, c), xytext=(6, -12), textcoords="offset points", color=TINTA)
    ax[1].set(title="Captura de maus (teste)", xlabel="% da carteira recusada (maior PD primeiro)",
              ylabel="% dos maus capturados")
    ax[1].xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax[1].legend(frameon=False)
    fig.savefig(FIGURES / "04_ordenacao.png")
    plt.close(fig)
    return g.reset_index().astype({"dec": int}).to_dict(orient="records")


def _confusao(y, p, corte: float) -> dict:
    prev = p >= corte
    vp, fn = int((prev & (y == 1)).sum()), int((~prev & (y == 1)).sum())
    fp, vn = int((prev & (y == 0)).sum()), int((~prev & (y == 0)).sum())
    return {"corte_pd": corte, "vp": vp, "fn": fn, "fp": fp, "vn": vn,
            "recall_maus": vp / (vp + fn), "precisao": vp / max(vp + fp, 1),
            "especificidade": vn / (vn + fp), "taxa_sinalizados": (vp + fp) / len(y)}


def _fig_confusao(y, p, corte: float) -> dict:
    """Matriz de confusão no corte do KS (escolhido na validação): quantos inadimplentes o modelo acha."""
    c = _confusao(y, p, corte)
    m = np.array([[c["vn"], c["fp"]], [c["fn"], c["vp"]]])
    linhas = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for a, valores, titulo in [(ax[0], m / m.sum(), "Contagem (% do total)"),
                               (ax[1], linhas, "Taxa por classe real (% da linha)")]:
        a.imshow(linhas, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                txt = f"{m[i, j]:,}\n({valores[i, j]:.1%})".replace(",", ".") if a is ax[0] else f"{valores[i, j]:.1%}"
                a.text(j, i, txt, ha="center", va="center", fontsize=12, color="white" if linhas[i, j] > 0.5 else TINTA)
        a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Previsto bom", "Previsto mau"],
              yticklabels=["Real bom", "Real mau"], title=titulo)
        a.grid(False)
    fig.suptitle(f"Matriz de confusão (teste) com corte PD ≥ {corte:.1%}: "
                 f"{c['recall_maus']:.0%} dos inadimplentes encontrados", color=TINTA)
    fig.savefig(FIGURES / "04_matriz_confusao.png")
    plt.close(fig)
    return c


def _fig_trade_off(y, p, corte: float) -> list[dict]:
    """Para cada corte de PD: % de maus achados, precisão e % da carteira sinalizada."""
    cortes = np.quantile(p, np.linspace(0.02, 0.98, 49))
    t = pd.DataFrame([_confusao(y, p, c) for c in cortes])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t["corte_pd"], t["recall_maus"], color=LARANJA, label="% dos maus encontrados (recall)")
    ax.plot(t["corte_pd"], t["precisao"], color=AZUL, label="% de maus entre os sinalizados (precisão)")
    ax.plot(t["corte_pd"], t["taxa_sinalizados"], color=TINTA2, ls=":", label="% da carteira sinalizada")
    ax.axvline(corte, color=TINTA, lw=1, ls="--")
    ax.annotate(f"corte KS\n{corte:.1%}", (corte, 0.95), xytext=(5, 0), textcoords="offset points", color=TINTA, va="top")
    ax.set(title="Trade-off por corte de PD (teste)", xlabel="Corte de PD (sinaliza como mau se PD ≥ corte)",
           ylabel="Proporção", ylim=(0, 1.02))
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "04_trade_off_corte.png")
    plt.close(fig)
    alvos = t.iloc[[np.argmin(abs(t["taxa_sinalizados"] - q)) for q in (0.1, 0.2, 0.3, 0.5)]]
    return alvos.round(4).to_dict(orient="records")


def _fig_shap_dependencia(X: pd.DataFrame, contrib: pd.DataFrame, top: list[str]):
    """Valor da variável vs efeito SHAP: mostra a direção do efeito (sobe ou desce o risco)."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    amostra = X.sample(min(len(X), 5000), random_state=0).index
    for a, f in zip(axes.ravel(), top[:6]):
        x = pd.to_numeric(X.loc[amostra, f], errors="coerce")
        a.scatter(x, contrib.loc[amostra, f], s=4, alpha=0.3, color=AZUL, linewidths=0)
        a.axhline(0, color=TINTA2, lw=0.8)
        a.set(title=f, ylabel="SHAP (log-odds)" if a in axes[:, 0] else "")
        lo, hi = np.nanquantile(x, [0.01, 0.99])
        if np.isfinite(lo) and hi > lo:
            a.set_xlim(lo, hi)  # corta outliers extremos para a forma ficar legível
    fig.suptitle("Dependência SHAP das 6 variáveis mais importantes (teste) — acima de 0 aumenta a PD", color=TINTA)
    fig.tight_layout()
    fig.savefig(FIGURES / "04_shap_dependencia.png")
    plt.close(fig)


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
    y_te = te[TARGET].to_numpy()
    _fig_ks(y_te, p_te)
    res["decis_teste"] = _fig_ordenacao(y_te, p_te)
    # corte do KS escolhido na validação (não no teste) para a matriz de confusão
    fpr, tpr, thr = roc_curve(val[TARGET], p_val)
    corte_ks = float(thr[np.argmax(tpr - fpr)])
    res["matriz_confusao_teste"] = _fig_confusao(y_te, p_te, corte_ks)
    res["trade_off_corte_teste"] = _fig_trade_off(y_te, p_te, corte_ks)
    contrib = pd.DataFrame(model.predict(te[feats], pred_contrib=True)[:, :-1], columns=feats, index=te.index)
    res["shap_top15"] = _fig_shap(contrib).round(4).to_dict()
    _fig_shap_dependencia(te[feats], contrib, list(res["shap_top15"]))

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
