"""Environment inspection and verification utility.

Provides diagnostics for system platform, Python runtime, and critical
computer vision and testing dependencies.
"""

import importlib.metadata
import platform
import sys
from typing import Any


CRITICAL_PACKAGES = [
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
    ("streamlit", "streamlit"),
    ("matplotlib", "matplotlib"),
    ("pillow", "PIL"),
    ("pytest", "pytest"),
    ("PyYAML", "yaml"),
]


def inspect_environment() -> dict[str, Any]:
    """Inspect the current Python environment and dependency versions.

    Returns:
        dict[str, Any]: Environment diagnostics including Python runtime details,
            OS metadata, and package availability/versions.
    """
    package_status: dict[str, dict[str, Any]] = {}
    all_available = True

    for dist_name, import_name in CRITICAL_PACKAGES:
        try:
            module = __import__(import_name)
            version = getattr(module, "__version__", None)
            if version is None:
                try:
                    version = importlib.metadata.version(dist_name)
                except importlib.metadata.PackageNotFoundError:
                    version = "available"

            package_status[import_name] = {
                "distribution": dist_name,
                "installed": True,
                "version": version,
            }
        except ImportError as exc:
            all_available = False
            package_status[import_name] = {
                "distribution": dist_name,
                "installed": False,
                "version": None,
                "error": str(exc),
            }

    return {
        "python_version": sys.version.split()[0],
        "python_full_version": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "system": platform.system(),
        "packages": package_status,
        "all_critical_packages_available": all_available,
    }
