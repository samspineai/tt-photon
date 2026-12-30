"""The chip code needs Tenstorrent hardware to run, but it must at least import and expose what the scripts use.
ttnn is replaced by a stand-in here, so this catches renames and missing names, not wrong math."""

import ast
import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted((ROOT / "chip").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))


@pytest.fixture(scope="module")
def modules():
    had = sys.modules.get("ttnn")
    sys.modules["ttnn"] = MagicMock()
    for name in ("photon.tt_single", "photon.tt_streams"):
        sys.modules.pop(name, None)
    mods = {n: importlib.import_module(n) for n in ("photon.model", "photon.names", "photon.tt_single", "photon.tt_streams")}
    yield mods
    for name in ("photon.tt_single", "photon.tt_streams"):
        sys.modules.pop(name, None)
    if had is None:
        sys.modules.pop("ttnn", None)
    else:
        sys.modules["ttnn"] = had


def test_chip_modules_expose_their_classes(modules):
    for name in ("TtPhotonB", "TtVanillaB", "TtStackB", "read", "use_mesh", "dev_t"):
        assert hasattr(modules["photon.tt_streams"], name)
    for name in ("CFG", "decode_matmul_cfg"):
        assert hasattr(modules["photon.tt_single"], name)


@pytest.mark.parametrize("script", SCRIPTS, ids=[s.name for s in SCRIPTS])
def test_script_imports_exist(script, modules):
    tree = ast.parse(script.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("photon"):
            for alias in node.names:
                target = f"{node.module}.{alias.name}"
                if target in modules or alias.name in ("model", "names"):
                    continue
                assert hasattr(modules[node.module], alias.name), f"{script.name}: {node.module} has no {alias.name}"


def test_friendly_names_map_to_code_names(modules):
    names = modules["photon.names"]
    assert names.mode("fast") == "open" and names.mode("closed") == "closed"
    assert names.model("hierarchical") == "photon" and names.model("normal") == "vanilla"
    assert names.train_model("hierarchical") == "photon_dual" and names.train_model("normal") == "vanilla"
    with pytest.raises(SystemExit):
        names.train_model("gpt")
