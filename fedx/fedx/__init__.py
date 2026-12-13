"""FedX: federated, explainable XGBoost+LightGBM ensemble IDS (research code)."""
from .config import FedXConfig
from .data import load_cic_iov2024, make_synthetic, prepare_splits
from .server import FedXSimulation

__all__ = ["FedXConfig", "load_cic_iov2024", "make_synthetic", "prepare_splits", "FedXSimulation"]
