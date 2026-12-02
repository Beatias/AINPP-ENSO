from .gsmap import AINPPPBLATAMDataset
from .gsmap_enso import AINPPPBLATAMEnsoDataset
from .gsmap_oni import AINPPPBLATAMBalancedEnsoDataset

NowcastingDataset = AINPPPBLATAMDataset

__all__ = [
    "AINPPPBLATAMDataset",
    "AINPPPBLATAMEnsoDataset",
    "AINPPPBLATAMBalancedEnsoDataset",
    "NowcastingDataset",
]