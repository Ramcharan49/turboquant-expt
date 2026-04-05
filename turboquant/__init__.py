from pathlib import Path
from pkgutil import extend_path
import sys


SRC_ROOT = Path(__file__).resolve().parent.parent / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

__path__ = extend_path(__path__, __name__)
