"""Supaya `import auv_sim` jalan tanpa instalasi: cari folder auv-sim di sebelah folder drl."""
import sys
from pathlib import Path


def ensure_auv_sim():
    try:
        import auv_sim  # noqa: F401
        return
    except ImportError:
        pass
    root = Path(__file__).resolve().parents[1]
    for cand in (root / "auv-sim" / "auv-sim", root / "auv-sim"):
        if (cand / "auv_sim" / "__init__.py").exists():
            sys.path.insert(0, str(cand))
            return
    raise ImportError("Folder auv_sim tidak ditemukan. Set PYTHONPATH ke folder yang berisi auv_sim/.")


ensure_auv_sim()
