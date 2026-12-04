"""Split out-of-time 70/15/15 pela data do pedido + 5 folds no treino, agrupados por cliente e estratificados pelo alvo."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CLIENTE, ID, N_FOLDS, PROCESSED, SEED, TARGET

CORTES = (0.70, 0.85)  # quantis da data do pedido: treino | validação | teste


def make_split(df: pd.DataFrame) -> pd.DataFrame:
    q1, q2 = df["data_pedido"].quantile(CORTES)
    split = np.select([df["data_pedido"] <= q1, df["data_pedido"] <= q2], ["treino", "validacao"], "teste")
    out = pd.DataFrame({ID: df[ID], "split": split, "fold": np.nan})
    tr = np.flatnonzero(split == "treino")
    cv = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
    for k, (_, va) in enumerate(cv.split(tr, df[TARGET].iloc[tr], df[CLIENTE].iloc[tr]), 1):
        out.iloc[tr[va], out.columns.get_loc("fold")] = k  # cliente nunca aparece em dois folds
    return out


def load_split() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "split_ids.parquet")


def main():
    df = pd.read_parquet(PROCESSED / "base_modelagem.parquet")
    s = make_split(df)
    s.to_parquet(PROCESSED / "split_ids.parquet", index=False)
    print(df.assign(split=s["split"]).groupby("split").agg(contratos=(TARGET, "size"), taxa_maus=(TARGET, "mean"),
                                                            inicio=("data_pedido", "min"), fim=("data_pedido", "max")))


if __name__ == "__main__":
    main()
