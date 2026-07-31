"""driftradar: statistical drift detection sidecar for ML services.

scipy provides the underlying two-sample tests (KS, chi-squared). Everything
around them, sliding windows, multiple-testing correction, the alert state
machine, the HTTP sidecar and Prometheus exposition, is built in this package.
"""

from driftradar.config import Settings
from driftradar.radar import DriftRadar

__version__ = "0.1.0"
__all__ = ["DriftRadar", "Settings", "__version__"]
