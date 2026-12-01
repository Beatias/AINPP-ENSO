"""
Extensão do AINPPPBLATAMDataset com a estação do ano
(verão, outono, inverno, primavera) codificada em one-hot e usada como feature.

Salvar como: ainpp_pb_latam/datasets/gsmap_season.py

Dois modos de uso (parâmetro `season_mode`):

* "channels" (padrão): o one-hot é replicado no tempo e no espaço e concatenado
  ao tensor de entrada. x passa de (T, 1, H, W) para (T, 5, H, W).
  Funciona com qualquer backbone convolucional, bastando trocar
  in_channels de 1 para 5 (ou usar `dataset.in_channels`).

* "vector": x continua (T, 1, H, W) e o one-hot sai separado, shape (4,).
  Útil se você for condicionar o modelo (concat no bottleneck, FiLM, etc.).
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from ainpp_pb_latam.datasets.gsmap import AINPPPBLATAMDataset

# Ordem FIXA das colunas do one-hot. Não use pd.get_dummies: ele só cria
# colunas das categorias presentes, e a ordem/dimensão poderia mudar entre
# train/validation/test.
SEASON_CLASSES: Tuple[str, ...] = ("verao", "outono", "inverno", "primavera")
SEASON_TO_CODE: Dict[str, int] = {c: i for i, c in enumerate(SEASON_CLASSES)}

# Convenção astronômica para o Hemisfério Sul:
# - Verão:    ~21/dez a ~20/mar  -> jan, fev (e mar por maioria de dias no mês)
# - Outono:   ~20/mar a ~21/jun  -> abr, mai (e jun por maioria de dias no mês)
# - Inverno:  ~21/jun a ~22/set  -> jul, ago (e set por maioria de dias no mês)
# - Primavera:~22/set a ~21/dez  -> out, nov (e dez por maioria de dias no mês)
_MONTH_TO_SEASON_ASTRONOMICAL_SOUTH: Dict[int, str] = {
    1: "verao",
    2: "verao",
    3: "verao",
    4: "outono",
    5: "outono",
    6: "outono",
    7: "inverno",
    8: "inverno",
    9: "inverno",
    10: "primavera",
    11: "primavera",
    12: "primavera",
}

# Convenção meteorológica (meses inteiros):
# - Verão: dez, jan, fev
# - Outono: mar, abr, mai
# - Inverno: jun, jul, ago
# - Primavera: set, out, nov
_MONTH_TO_SEASON_METEOROLOGICAL: Dict[int, str] = {
    12: "verao",
    1: "verao",
    2: "verao",
    3: "outono",
    4: "outono",
    5: "outono",
    6: "inverno",
    7: "inverno",
    8: "inverno",
    9: "primavera",
    10: "primavera",
    11: "primavera",
}


def build_season_index(
    time_values: np.ndarray,
    season_convention: str = "astronomical_south",
) -> np.ndarray:
    """
    Mapeia cada passo de tempo do Zarr para o código inteiro da estação do ano.
    Retorna um array int64 de shape (T,).
    """
    if season_convention == "astronomical_south":
        month_map = _MONTH_TO_SEASON_ASTRONOMICAL_SOUTH
    elif season_convention == "meteorological":
        month_map = _MONTH_TO_SEASON_METEOROLOGICAL
    else:
        raise ValueError(
            "season_convention deve ser 'astronomical_south' ou 'meteorological'."
        )

    months = pd.DatetimeIndex(time_values).month
    seasons = [month_map[int(m)] for m in months]
    return np.array([SEASON_TO_CODE[s] for s in seasons], dtype=np.int64)


class AINPPPBLATAMSeasonDataset(AINPPPBLATAMDataset):
    """
    AINPPPBLATAMDataset + estação do ano (verão, outono, inverno, primavera) em one-hot.

    Args:
        season_mode: "channels" -> x vira (T, 1+4, H, W);
                     "vector"   -> retorna (x, y, onehot[4]).
        season_reference: instante usado para definir a estação da amostra.
            "last_input"   -> último frame de entrada (momento de emissão da
                              previsão; é o que estaria disponível em
                              operação). Padrão.
            "target_start" -> primeiro frame alvo (t+1).
        season_convention: "astronomical_south" (padrão) ou "meteorological".
        Demais argumentos: iguais aos do AINPPPBLATAMDataset.
    """

    def __init__(
        self,
        *args,
        season_mode: str = "channels",
        season_reference: str = "last_input",
        season_convention: str = "astronomical_south",
        return_metadata: bool = False,
        **kwargs,
    ) -> None:
        if season_mode not in ("channels", "vector"):
            raise ValueError("season_mode deve ser 'channels' ou 'vector'.")
        if season_reference not in ("last_input", "target_start"):
            raise ValueError(
                "season_reference deve ser 'last_input' ou 'target_start'."
            )

        # A classe base só devolve t0 via metadata. Forçamos return_metadata=True
        # internamente e respeitamos a escolha do usuário na saída.
        self._user_return_metadata = return_metadata
        super().__init__(*args, return_metadata=True, **kwargs)

        self.season_mode = season_mode
        self.season_reference = season_reference
        self.season_convention = season_convention

        self.season_idx = build_season_index(
            self.ds["time"].values,
            season_convention=season_convention,
        )  # (T,)
        self._onehot = torch.eye(len(SEASON_CLASSES), dtype=self.dtype)  # (4, 4)

    @property
    def in_channels(self) -> int:
        """Número de canais de entrada que o modelo deve esperar."""
        return 1 + (len(SEASON_CLASSES) if self.season_mode == "channels" else 0)

    def __getitem__(self, idx: int):
        x, y, meta = super().__getitem__(idx)

        offset = (
            self.input_timesteps - 1
            if self.season_reference == "last_input"
            else self.input_timesteps
        )
        code = int(self.season_idx[meta["t0"] + offset])
        onehot = self._onehot[code]  # (4,)

        if self.season_mode == "channels":
            T, _, H, W = x.shape
            season_ch = onehot.view(1, -1, 1, 1).expand(T, -1, H, W)
            x = torch.cat([x, season_ch], dim=1)  # (T, 5, H, W)
            out = (x, y)
        else:
            out = (x, y, onehot.clone())

        if self._user_return_metadata:
            meta["season"] = SEASON_CLASSES[code]
            return (*out, meta)
        return out