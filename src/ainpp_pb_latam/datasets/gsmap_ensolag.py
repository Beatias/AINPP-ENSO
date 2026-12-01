"""
Extensão do AINPPPBLATAMDataset com o índice ONI contínuo e defasado (lagged),
evitando vazamento de dados futuros em operação.
"""

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
import torch

from ainpp_pb_latam.datasets.gsmap import AINPPPBLATAMDataset


def load_oni_table(csv_path: Union[str, Path]) -> pd.Series:
    """
    Lê o ONI_classificado.csv (colunas: Date, ONI, ...) e devolve uma
    Series indexada por mês (Period[M]) com o valor contínuo (float32) do ONI.
    """
    df = pd.read_csv(csv_path, parse_dates=["Date"])

    if "ONI" not in df.columns:
        raise ValueError("Coluna 'ONI' não encontrada no CSV.")
    if df["ONI"].isna().any():
        raise ValueError("Há valores NaN na coluna 'ONI' do CSV.")

    df["period"] = df["Date"].dt.to_period("M")
    if df["period"].duplicated().any():
        raise ValueError("Há meses duplicados no CSV do ONI.")

    return pd.Series(
        df["ONI"].to_numpy(dtype=np.float32),
        index=pd.PeriodIndex(df["period"]),
        name="oni_value",
    )


def build_oni_index(
    time_values: np.ndarray,
    oni_table: pd.Series,
    lag_months: int = 2,
) -> np.ndarray:
    """
    Mapeia cada passo de tempo do Zarr para o valor do ONI com atraso de
    `lag_months` meses. Retorna um array float32 de shape (T,).
    """
    if lag_months < 0:
        raise ValueError("lag_months deve ser >= 0.")

    # Subtrai os meses diretamente do PeriodIndex (seguro contra buracos no CSV)
    periods = pd.DatetimeIndex(time_values).to_period("M") - lag_months
    mapped = oni_table.reindex(periods)

    if mapped.isna().any():
        missing = sorted({str(p) for p in periods[mapped.isna().to_numpy()]})
        raise ValueError(
            f"Meses defasados (lag={lag_months}) sem ONI no CSV: {missing[:5]}"
            f"{' ...' if len(missing) > 5 else ''}"
        )
    return mapped.to_numpy(dtype=np.float32)


class AINPPPBLATAMOniDataset(AINPPPBLATAMDataset):
    """
    AINPPPBLATAMDataset + ONI contínuo defasado.

    Args:
        enso_csv: caminho do ONI_classificado.csv.
        lag_months: atraso em meses aplicado ao ONI (padrão=2 para operação real).
        oni_scale: divisor para normalizar o ONI (padrão=3.0 -> faixa ~[-1, 1]).
        enso_mode: "channels" -> x vira (T, 2, H, W);
                   "vector"   -> retorna (x, y, oni[1]).
        enso_reference: "last_input" (padrão) ou "target_start".
    """

    def __init__(
        self,
        *args,
        enso_csv: Union[str, Path],
        lag_months: int = 2,
        oni_scale: float = 3.0,
        enso_mode: str = "channels",
        enso_reference: str = "last_input",
        return_metadata: bool = False,
        **kwargs,
    ) -> None:
        if enso_mode not in ("channels", "vector"):
            raise ValueError("enso_mode deve ser 'channels' ou 'vector'.")
        if enso_reference not in ("last_input", "target_start"):
            raise ValueError("enso_reference deve ser 'last_input' ou 'target_start'.")

        self._user_return_metadata = return_metadata
        super().__init__(*args, return_metadata=True, **kwargs)

        self.lag_months = lag_months
        self.oni_scale = float(oni_scale)
        self.enso_mode = enso_mode
        self.enso_reference = enso_reference

        table = load_oni_table(enso_csv)
        self.oni_values = build_oni_index(
            self.ds["time"].values, table, lag_months=lag_months
        )  # (T,)

    @property
    def in_channels(self) -> int:
        """Número de canais de entrada que o modelo deve esperar."""
        return 1 + (1 if self.enso_mode == "channels" else 0)

    def __getitem__(self, idx: int):
        x, y, meta = super().__getitem__(idx)

        offset = (
            self.input_timesteps - 1
            if self.enso_reference == "last_input"
            else self.input_timesteps
        )
        oni_raw = float(self.oni_values[meta["t0"] + offset])
        oni_norm = oni_raw / self.oni_scale
        oni_tensor = torch.tensor([oni_norm], dtype=self.dtype)  # (1,)

        if self.enso_mode == "channels":
            T, _, H, W = x.shape
            oni_ch = oni_tensor.view(1, 1, 1, 1).expand(T, 1, H, W)
            x = torch.cat([x, oni_ch], dim=1)  # (T, 2, H, W)
            out = (x, y)
        else:
            out = (x, y, oni_tensor)

        if self._user_return_metadata:
            meta["oni_raw"] = oni_raw
            meta["oni_lag_months"] = self.lag_months
            return (*out, meta)
        return out