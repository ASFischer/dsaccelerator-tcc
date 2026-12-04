"""Optuna + LightGBM: maximiza a AUC média da CV de 5 folds agrupada por cliente; ablação sem histórico; modelo final."""
import json

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CLIENTE, ID, MODELS, N_FOLDS, PROCESSED, REPORTS, SEED, TARGET
from src.features import feature_names
from src.split import load_split

BASE = {"objective": "binary", "metric": "auc", "verbosity": -1, "seed": SEED, "bagging_freq": 1}
N_TRIALS = 40
PACIENCIA = 100  # early stopping: para quando a AUC média da CV não melhora em 100 árvores
HISTORICO = ("hist_", "parc_")


def load_train() -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_parquet(PROCESSED / "base_modelagem.parquet").merge(load_split(), on=ID)
    return df, feature_names(df)


def cv_auc(trn: pd.DataFrame, feats: list[str], params: dict) -> tuple[float, int]:
    """AUC média nos folds de `trn['fold']` e o número de árvores em que ela é máxima."""
    folds = [(np.flatnonzero(trn["fold"] != k), np.flatnonzero(trn["fold"] == k)) for k in range(1, N_FOLDS + 1)]
    r = lgb.cv(params | BASE, lgb.Dataset(trn[feats], trn[TARGET]), num_boost_round=5000, folds=folds,
               callbacks=[lgb.early_stopping(PACIENCIA, verbose=False)])
    return float(max(r["valid auc-mean"])), len(r["valid auc-mean"])


def oof_raw(d: pd.DataFrame, feats: list[str], params: dict, n_rounds: int) -> pd.DataFrame:
    """Log-odds fora da amostra (5 folds agrupados por cliente): base honesta para calibrar o modelo final."""
    raw = np.zeros(len(d))
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for tr, va in cv.split(d, d[TARGET], d[CLIENTE]):
        m = lgb.train(params | BASE, lgb.Dataset(d[feats].iloc[tr], d[TARGET].iloc[tr]), n_rounds)
        raw[va] = m.predict(d[feats].iloc[va], raw_score=True)
    return pd.DataFrame({ID: d[ID], "raw_oof": raw})


def _espaco(t: optuna.Trial) -> dict:
    return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": t.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 20, 500, log=True),
            "feature_fraction": t.suggest_float("feature_fraction", 0.3, 1.0),
            "bagging_fraction": t.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l1": t.suggest_float("lambda_l1", 1e-3, 10, log=True),
            "lambda_l2": t.suggest_float("lambda_l2", 1e-3, 10, log=True)}


def main():
    df, feats = load_train()
    trn = df[df["split"] == "treino"].reset_index(drop=True)

    def objetivo(t):
        auc, n = cv_auc(trn, feats, _espaco(t))
        t.set_user_attr("n_rounds", n)
        return auc

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objetivo, n_trials=N_TRIALS, show_progress_bar=False)
    best, n_rounds = study.best_params, study.best_trial.user_attrs["n_rounds"]

    sem_hist = [f for f in feats if not f.startswith(HISTORICO)]
    MODELS.mkdir(exist_ok=True)
    selecao = lgb.train(best | BASE, lgb.Dataset(trn[feats], trn[TARGET]), n_rounds)
    selecao.save_model(str(MODELS / "lgbm_treino.txt"))  # só para medir o ganho do retreino no teste

    # modelo final com treino + validação: o dado mais recente vale ~+0,009 de AUC no período seguinte
    tv = df[df["split"].isin(["treino", "validacao"])].reset_index(drop=True)
    oof_raw(tv, feats, best, n_rounds).to_parquet(MODELS / "oof_treino_validacao.parquet", index=False)
    model = lgb.train(best | BASE, lgb.Dataset(tv[feats], tv[TARGET]), n_rounds)
    gain = pd.Series(model.feature_importance("gain"), index=feats)
    model.save_model(str(MODELS / "lgbm.txt"))
    (MODELS / "features.json").write_text(json.dumps(feats, ensure_ascii=False), encoding="utf-8")
    study.trials_dataframe().to_csv(REPORTS / "03_optuna_trials.csv", index=False)
    res = {"cv_auc": study.best_value, "cv_gini": 2 * study.best_value - 1, "n_rounds": n_rounds, "params": best,
           "ablacao_sem_historico_cv_auc": cv_auc(trn, sem_hist, best)[0], "n_features": len(feats),
           "top10_importancia_gain": (gain / gain.sum()).sort_values(ascending=False).head(10).round(4).to_dict()}
    (REPORTS / "03_modelagem.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
