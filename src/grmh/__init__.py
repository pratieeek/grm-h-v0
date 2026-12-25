# GRM-H — partitioned HDC memory, GRM context, CTM refinement.
from .context import GRMContext
from .memory import PartitionedMemory
from .model import GRMH
from .representation import RepresentationMap

__all__ = ["GRMH", "GRMContext", "PartitionedMemory", "RepresentationMap"]
__version__ = "0.1.0"
