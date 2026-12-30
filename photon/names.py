"""Names used on the command line and in the README, mapped to the names used in the code and result files.

README and command line     code and result files
hierarchical                photon
normal                      vanilla
closed-loop mode (closed)   closed
fast mode (fast)            open
"""

_MODE = {"fast": "open"}
_MODEL = {"hierarchical": "photon", "normal": "vanilla"}
_TRAIN = {
    "hierarchical": "photon_dual",
    "hierarchical_fast": "photon",
    "hierarchical_closed": "photon_closed",
    "normal": "vanilla",
}


def mode(name):
    return _MODE.get(name, name)


def model(name):
    return _MODEL.get(name, name)


def train_model(name):
    name = _TRAIN.get(name, name)
    if name not in ("photon", "photon_closed", "photon_dual", "vanilla"):
        raise SystemExit(f"unknown model {name!r}: use hierarchical or normal")
    return name
