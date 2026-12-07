"""Independent single-view synthetic candidate."""
from pathlib import Path
import sys

# The app can load the package with only work/ initially in its module path.
WORKSPACE=Path(__file__).resolve().parents[4]
if str(WORKSPACE) not in sys.path:
    sys.path.append(str(WORKSPACE))

from .runtime import predict

__all__=['predict']
