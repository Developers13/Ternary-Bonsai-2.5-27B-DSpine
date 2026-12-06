#!/usr/bin/env python3
"""Read-only portable wrapper that runs 06_train_dspine_5l_ternary_lsq against SHA-locked 03_train_dspine_r4.py."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

EXPECTED_SHAS = {
    "r4_trainer": "89ed90e2908e3b009e3eb9efae9c02c5205f88256d321f2eae541cb968f6d1bc",
    "entry_06": "e0d537a23c0be4d376fc076afd72090a35455face7d9c44ab9a10955d4d4131c",
    "lsq_qat": "b64b9243b67a7cbf56a7d4ed2718ec543b6d19e33f5dd446084c5dde66d3000f",
}


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_path(env_name: str, candidates: list[Path], label: str) -> Path:
    val = os.environ.get(env_name, "").strip()
    if val:
        p = Path(val).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"{env_name}={p} not found ({label})")
        return p
    for c in candidates:
        c_res = c.expanduser().resolve()
        if c_res.is_file():
            return c_res
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"Could not locate {label}; set {env_name}. Tried: {tried}")


def resolve_and_verify() -> tuple[Path, Path, Path]:
    here = Path(__file__).resolve().parent
    work = Path(os.environ.get("WORK", str(here.parent))).expanduser().resolve()

    r4_trainer = _resolve_path(
        "DSPINE_R4_TRAINER",
        [
            here / "03_train_dspine_r4.py",
            work / "03_train_dspine_r4.py",
            work / "r4_teacher_72dfdda7/03_train_dspine_r4.py",
            Path(os.path.expanduser("~/eval/r4_teacher_72dfdda7/03_train_dspine_r4.py")),
        ],
        "03_train_dspine_r4.py",
    )

    ternary_env = os.environ.get("DSPINE_TERNARY_DIR", "").strip()
    if ternary_env:
        ternary_dir = Path(ternary_env).expanduser().resolve()
        entry_06 = ternary_dir / "06_train_dspine_5l_ternary_lsq.py"
    else:
        entry_06 = _resolve_path(
            "DSPINE_ENTRY_06",
            [
                here / "ternary_teacher/06_train_dspine_5l_ternary_lsq.py",
                work / "ternary_teacher/06_train_dspine_5l_ternary_lsq.py",
                work / "dspine_bonsai25_train/ternary_teacher/06_train_dspine_5l_ternary_lsq.py",
                Path(os.path.expanduser("~/Documents/devin-workspace/dspine_bonsai25_train/ternary_teacher/06_train_dspine_5l_ternary_lsq.py")),
            ],
            "06_train_dspine_5l_ternary_lsq.py",
        )
        ternary_dir = entry_06.parent

    lsq_qat = ternary_dir / "lsq_qat.py"
    if not entry_06.is_file() or not lsq_qat.is_file():
        raise FileNotFoundError(f"Missing required files inside ternary_dir={ternary_dir}")

    checks = {
        "r4_trainer": r4_trainer,
        "entry_06": entry_06,
        "lsq_qat": lsq_qat,
    }
    for key, path in checks.items():
        actual = _sha256(path)
        expected = EXPECTED_SHAS[key]
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {key} ({path}): got {actual}, expected {expected}")
        print(f"[entry_r4] verified {key}: {path} (sha256={actual[:12]}...)", flush=True)

    return ternary_dir, entry_06, r4_trainer


def main() -> int:
    ternary_dir, entry_06, r4_trainer = resolve_and_verify()
    if "--self-check" in sys.argv[1:]:
        print("[entry_r4] SELF_CHECK_OK", flush=True)
        return 0

    if str(ternary_dir) not in sys.path:
        sys.path.insert(0, str(ternary_dir))
    spec = importlib.util.spec_from_file_location("entry06_r4", entry_06)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["entry06_r4"] = mod
    spec.loader.exec_module(mod)
    mod.TRAINER = r4_trainer
    return int(mod.main())


if __name__ == "__main__":
    raise SystemExit(main())
