# Condition: real-card Mars GPU machine with HPCC SDK (HPCC_PATH, default /opt/hpcc)
# and a Python env with tilelang (hpcc build) + mars torch installed.
# Run via run_all.sh (one-click) or: pytest mars/tests/test_01_import_smoke.py -v
# NOTE: HPCC_PATH must be exported BEFORE importing torch (mars torch gates
# USE_HPCC on it); the runner and this file both set it up front.
import os
import sys
from pathlib import Path

os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
if os.path.join(os.environ["HPCC_PATH"], "ompi", "lib") not in os.environ.get("LD_LIBRARY_PATH", ""):
    # tilelang import requires libmpi.so.40 from $HPCC_PATH/ompi/lib; if the
    # interpreter was started without it, dlopen will fail -> skip loudly.
    try:
        import ctypes

        ctypes.CDLL("libmpi.so.40")
    except OSError:
        import pytest

        pytest.skip(
            "libmpi.so.40 not loadable: start via run_all.sh or export "
            "LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH",
            allow_module_level=True,
        )

import pytest  # noqa: E402

import tilelang  # noqa: E402
import tilelang.hpcc  # noqa: E402,F401  (backend registration side effect)


def test_version_matches_VERSION_file():
    """Installed tilelang version equals the repo VERSION file content."""
    version_file = Path(__file__).resolve().parents[2] / "VERSION"
    if not version_file.exists():
        pytest.skip("VERSION file not found (run from repo checkout)")
    expected = version_file.read_text().strip()
    assert tilelang.__version__ == expected, (
        f"tilelang.__version__={tilelang.__version__!r} != VERSION={expected!r}"
    )


def test_hpcc_backend_registered():
    """tilelang.hpcc backend is importable and registers via register_device_codegen."""
    from tilelang.hpcc import codegen  # noqa: F401
    import tvm  # noqa: F401
    from tvm.target import Target
    from tilelang.backend.device_codegen import resolve_device_codegen

    target = Target({"kind": "hpcc", "mcpu": "htcore1000"})
    gen = resolve_device_codegen(target)
    assert gen is not None, "hpcc device codegen not registered"


def test_auto_target_is_hpcc():
    """determine_target('auto') resolves to the hpcc target on this machine."""
    from tilelang.backend.target import determine_target
    from tilelang.hpcc.target import target_is_hpcc

    target = determine_target("auto", return_object=True)
    assert target_is_hpcc(target), f"auto target is not hpcc: {target}"
    assert "htcore" in str(target.attrs.get("mcpu", "")), f"unexpected mcpu: {target}"


def test_device_props_via_runtime():
    """Device architecture probing works (hpccinfo -> HTCORE family name)."""
    from tilelang.contrib.htcc import get_hpcc_arch

    arch = get_hpcc_arch(os.environ.get("HPCC_PATH", "/opt/hpcc"))
    assert arch in ("htcore1000", "htcore1500", "htcore1600"), f"unexpected arch: {arch}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
