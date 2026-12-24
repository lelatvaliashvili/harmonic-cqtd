# Loads the official HiFi-GAN architecture by Kong et al.
# Source: https://github.com/jik876/hifi-gan
# Revision: 4769534d45265d52a904b850da5a622601885777
# The upstream architecture is imported without modification.

import sys
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
HIFIGAN_DIR = ROOT_DIR / "external" / "hifi-gan"


def _load_module(name):
    path = HIFIGAN_DIR / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run git submodule update --init --recursive")
    spec = spec_from_file_location(f"hifigan_{name}", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def load_hifigan_models():
    """Load Generator, MultiPeriodDiscriminator and MultiScaleDiscriminator once."""
    # The original models.py imports 'utils' as if we ran it inside external/hifi-gan.
    # Give it the right utils.py just for that import, then restore our environment.
    previous = sys.modules.get("utils")
    utils = _load_module("utils")
    try:
        sys.modules["utils"] = utils
        return _load_module("models")
    finally:
        if previous is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous
