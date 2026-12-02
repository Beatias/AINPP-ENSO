"""
Extensão do AINPPPBLATAMDataset com a fase ENSO (El Niño / La Niña / Neutro)
codificada em one-hot (sem lag) + suporte a split balanceado por blocos temporais
para o AINPP-PB-LATAM-SAMPLE.zarr.

Salvar como: ainpp_pb_latam/datasets/gsmap_enso.py
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .gsmap import AINPPPBLATAMDataset

# Ordem FIXA das colunas do one-hot.
ENSO_CLASSES: Tuple[str, ...] = ("el_nino", "la_nina", "neutro")
ENSO_TO_CODE: Dict[str, int] = {c: i for i, c in enumerate(ENSO_CLASSES)}

# Mapeamento fixo do AINPP-PB-LATAM-SAMPLE.zarr
SAMPLE_GROUPS: List[Tuple[str, int]] = [
    ("train", 2022),       # la_nina
    ("validation", 2023),  # el_nino
    ("test", 2024),        # neutro
]

# Recortes (mês-dia) com 48h de buffer entre splits para evitar vazamento
BALANCED_SPLIT_WINDOWS: Dict[str, Tuple[str, str]] = {
    "train":      ("09-01 00:00", "10-31 23:00"),
    "validation": ("11-03 00:00", "11-15 23:00"),
    "test":       ("11-18 00:00", "11-30 23:00"),
}


def load_enso_table(csv_path: Union[str, Path]) -> pd.Series:
    """
    Lê o ONI_classificado.csv (colunas: Date, ONI, Classificacao) e devolve uma
    Series indexada por mês (Period[M]) com o código inteiro da fase ENSO.
    """
    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df["Classificacao"] = df["Classificacao"].str.strip().str.lower()

    unknown = set(df["Classificacao"]) - set(ENSO_CLASSES)
    if unknown:
        raise ValueError(f"Classes ENSO inesperadas no CSV: {sorted(unknown)}")

    df["period"] = df["Date"].dt.to_period("M")
    if df["period"].duplicated().any():
        raise ValueError("Há meses duplicados no CSV do ONI.")

    return pd.Series(
        df["Classificacao"].map(ENSO_TO_CODE).to_numpy(),
        index=pd.PeriodIndex(df["period"]),
        name="enso_code",
    )


def build_enso_index(time_values: np.ndarray, enso_table: pd.Series) -> np.ndarray:
    """
    Mapeia cada passo de tempo do Zarr para o código ENSO do respectivo mês (sem lag).
    Retorna um array int64 de shape (T,).
    """
    periods = pd.DatetimeIndex(time_values).to_period("M")
    mapped = enso_table.reindex(periods)
    if mapped.isna().any():
        missing = sorted({str(p) for p in periods[mapped.isna().to_numpy()]})
        raise ValueError(
            f"Meses do Zarr sem classificação ENSO no CSV: {missing[:5]}"
            f"{' ...' if len(missing) > 5 else ''}"
        )
    return mapped.to_numpy(dtype=np.int64)


class AINPPPBLATAMEnsoDataset(AINPPPBLATAMDataset):
    """
    AINPPPBLATAMDataset + fase ENSO em one-hot (sem lag) + filtro opcional por data.
    """

    def __init__(
        self,
        *args,
        enso_csv: Union[str, Path],
        enso_mode: str = "channels",
        enso_reference: str = "last_input",
        date_start: Optional[str] = None,
        date_end: Optional[str] = None,
        return_metadata: bool = False,
        **kwargs,
    ) -> None:
        if enso_mode not in ("channels", "vector"):
            raise ValueError("enso_mode deve ser 'channels' ou 'vector'.")
        if enso_reference not in ("last_input", "target_start"):
            raise ValueError("enso_reference deve ser 'last_input' ou 'target_start'.")

        self._user_return_metadata = return_metadata
        super().__init__(*args, return_metadata=True, **kwargs)

        self.enso_mode = enso_mode
        self.enso_reference = enso_reference

        # Filtra valid_t0 diretamente (funciona em Random Sampling e Determinístico)
        if date_start is not None or date_end is not None:
            times = pd.DatetimeIndex(self.ds["time"].values)
            t_start = pd.Timestamp(date_start) if date_start else times.min()
            t_end = pd.Timestamp(date_end) if date_end else times.max()

            self.valid_t0 = [
                t0
                for t0 in self.valid_t0
                if times[t0] >= t_start and times[t0 + self.sequence_length - 1] <= t_end
            ]
            if not self.valid_t0:
                raise ValueError(
                    f"Nenhuma janela válida em group='{self.group}' entre {t_start} e {t_end}."
                )

        table = load_enso_table(enso_csv)
        self.enso_idx = build_enso_index(self.ds["time"].values, table)  # (T,)
        self._onehot = torch.eye(len(ENSO_CLASSES), dtype=self.dtype)    # (3, 3)

    @property
    def in_channels(self) -> int:
        """Número de canais de entrada que o modelo deve esperar."""
        return 1 + (len(ENSO_CLASSES) if self.enso_mode == "channels" else 0)

    def __getitem__(self, idx: int):
        x, y, meta = super().__getitem__(idx)

        offset = (
            self.input_timesteps - 1
            if self.enso_reference == "last_input"
            else self.input_timesteps
        )
        code = int(self.enso_idx[meta["t0"] + offset])
        onehot = self._onehot[code]  # (3,)

        if self.enso_mode == "channels":
            T, _, H, W = x.shape
            enso_ch = onehot.view(1, -1, 1, 1).expand(T, -1, H, W)
            x = torch.cat([x, enso_ch], dim=1)  # (T, 4, H, W)
            out = (x, y)
        else:
            out = (x, y, onehot.clone())

        if self._user_return_metadata:
            meta["enso"] = ENSO_CLASSES[code]
            return (*out, meta)
        return out


class AINPPPBLATAMBalancedEnsoDataset(Dataset):
    """
    Wrapper compatível com Hydra: recebe group='train'|'validation'|'test' e
    monta automaticamente um dataset balanceado (1/3 la_nina, 1/3 el_nino, 1/3 neutro)
    com one-hot encoding a partir dos 3 grupos do AINPP-PB-LATAM-SAMPLE.zarr,
    sem cruzar fronteiras de ano.
    """

    def __init__(
        self,
        group: str = "train",
        steps_per_epoch: Optional[int] = None,
        seed: int = 42,
        **kwargs,
    ) -> None:
        super().__init__()
        if group not in BALANCED_SPLIT_WINDOWS:
            raise ValueError(
                f"group deve ser um de {list(BALANCED_SPLIT_WINDOWS.keys())}, recebido '{group}'."
            )

        self.group = group
        self.steps_per_epoch = steps_per_epoch
        self.rng = np.random.default_rng(seed)
        start_md, end_md = BALANCED_SPLIT_WINDOWS[group]

        self.sub_datasets: List[AINPPPBLATAMEnsoDataset] = []
        for idx_g, (orig_group, year) in enumerate(SAMPLE_GROUPS):
            ds = AINPPPBLATAMEnsoDataset(
                group=orig_group,
                steps_per_epoch=None,
                seed=seed + idx_g,
                date_start=f"{year}-{start_md}",
                date_end=f"{year}-{end_md}",
                **kwargs,
            )
            self.sub_datasets.append(ds)

        self._lengths = [len(ds) for ds in self.sub_datasets]
        self._cum_lengths = np.cumsum(self._lengths)

    @property
    def in_channels(self) -> int:
        return self.sub_datasets[0].in_channels

    def __len__(self) -> int:
        if self.steps_per_epoch is not None:
            return int(self.steps_per_epoch)
        return int(self._cum_lengths[-1])

    def __getitem__(self, idx: int):
        if self.steps_per_epoch is not None:
            # Sorteia igualmente entre as 3 fases (33.3% cada)
            ds_idx = int(self.rng.integers(0, len(self.sub_datasets)))
            sub_ds = self.sub_datasets[ds_idx]
            sample_idx = int(self.rng.integers(0, len(sub_ds)))
            return sub_ds[sample_idx]

        # Modo determinístico
        ds_idx = int(np.searchsorted(self._cum_lengths, idx, side="right"))
        prev = int(self._cum_lengths[ds_idx - 1]) if ds_idx > 0 else 0
        return self.sub_datasets[ds_idx][idx - prev]