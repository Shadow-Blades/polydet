"""Unit tests for tools/abi_check.py cross-language ABI parity enforcement."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ABI_CHECK_PATH = REPO_ROOT / "tools" / "abi_check.py"

_ABI_FILES: tuple[str, ...] = (
    "include/polydet.h",
    "include/polydet_crc.h",
    "include/polydet_notify.h",
    "python/polydet/_ffi.py",
    "python/polydet/arena.py",
    "ruby/lib/polydet.rb",
    "ruby/sig/polydet.rbs",
)


def _load_abi_check_module() -> Any:
    spec = importlib.util.spec_from_file_location("polydet_abi_check", ABI_CHECK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


abi_check = _load_abi_check_module()


class TestABIParity(unittest.TestCase):
    """Verify live repository ABI parity and negative drift detection."""

    def _make_synthetic_repo(self) -> Path:
        tmp = tempfile.TemporaryDirectory(prefix="polydet_abi_test_")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for rel_path in _ABI_FILES:
            src = REPO_ROOT / rel_path
            dst = root / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        return root

    def _replace_once(self, path: Path, old: str, new: str) -> None:
        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        self.assertEqual(
            count,
            1,
            f"Expected exact single occurrence of {old!r} in {path}, found {count}",
        )
        path.write_text(text.replace(old, new, 1), encoding="utf-8")

    def _assert_abi_fails(
        self,
        root: Path,
        expected_substrings: Sequence[str],
    ) -> Any:
        result = abi_check.check_abi(root)
        self.assertFalse(result.ok, f"Expected ABI check to fail for {root}, but it passed")
        self.assertTrue(result.errors, "Expected non-empty diagnostic error list")
        joined = "\n".join(result.errors)
        for needle in expected_substrings:
            self.assertIn(needle, joined, f"Expected {needle!r} in ABI errors:\n{joined}")
        return result

    def test_live_repo_passes_check_abi_with_zero_errors(self) -> None:
        result = abi_check.check_abi(REPO_ROOT)
        self.assertTrue(result.ok, f"Live repo ABI check failed:\n" + "\n".join(result.errors))
        self.assertEqual(result.errors, [])
        self.assertEqual(
            result.summary,
            {
                "constants": 11,
                "enums": 5,
                "enum_members": 33,
                "structs": 5,
                "struct_fields": 49,
                "functions": 41,
            },
        )

    def test_live_repo_cli_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ABI_CHECK_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"CLI failed (rc={proc.returncode}):\nstdout={proc.stdout}\nstderr={proc.stderr}",
        )
        self.assertIn("ABI parity OK:", proc.stdout)
        self.assertEqual(proc.stderr, "")

    def test_synthetic_pristine_copy_passes(self) -> None:
        root = self._make_synthetic_repo()
        result = abi_check.check_abi(root)
        self.assertTrue(result.ok, f"Pristine synthetic copy failed:\n" + "\n".join(result.errors))

    def test_drifted_struct_field_in_python_cdef_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "python/polydet/_ffi.py",
            "typedef struct pd_buf_desc {\n    uint32_t slot_id;",
            "typedef struct pd_buf_desc {\n    uint64_t slot_id;",
        )
        self._assert_abi_fails(
            root,
            (
                "pd_buf_desc_t",
                "slot_id",
                "sizeof(pd_buf_desc_t)",
            ),
        )

    def test_drifted_struct_field_in_ruby_struct_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "ruby/lib/polydet.rb",
            '      "uint8_t reserved[16]"',
            '      "uint8_t reserved[8]"',
        )
        self._assert_abi_fails(
            root,
            (
                "Native::EventStruct",
                "reserved",
                "sizeof fiddle=120 != c=128",
            ),
        )

    def test_drifted_struct_field_added_in_c_header_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "include/polydet.h",
            "    uint64_t state_hash;\n} pd_arena_stats_t;",
            "    uint64_t state_hash;\n    uint64_t extra_field;\n} pd_arena_stats_t;",
        )
        self._assert_abi_fails(
            root,
            (
                "pd_arena_stats_t",
                "field count mismatch",
                "StatsStruct",
                "extra_field",
            ),
        )

    def test_drifted_ruby_manual_slice_offset_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "ruby/lib/polydet.rb",
            'shape_all = ptr[48, 32].unpack("q<4")',
            'shape_all = ptr[52, 32].unpack("q<4")',
        )
        self._assert_abi_fails(
            root,
            (
                "PolyDet::BufferDesc.from_struct shape slice",
                "offset=52",
                "offset=48",
            ),
        )

    def test_mismatched_enum_value_in_python_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "python/polydet/arena.py",
            "class Runtime(IntEnum):\n    \"\"\"Runtime identifiers matching pd_runtime_t in include/polydet.h.\"\"\"\n\n    C = 1\n    PYTHON = 2",
            "class Runtime(IntEnum):\n    \"\"\"Runtime identifiers matching pd_runtime_t in include/polydet.h.\"\"\"\n\n    C = 1\n    PYTHON = 22",
        )
        self._assert_abi_fails(
            root,
            (
                "Python Runtime vs include/polydet.h",
                "PYTHON",
                "expected 2, got 22",
            ),
        )

    def test_mismatched_enum_value_in_ruby_and_rbs_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "ruby/lib/polydet.rb",
            "    ERR_CAUSAL = -8",
            "    ERR_CAUSAL = -88",
        )
        self._replace_once(
            root / "ruby/sig/polydet.rbs",
            "  PD_SLOT_PUBLISHED: Integer\n",
            "",
        )
        self._assert_abi_fails(
            root,
            (
                "PolyDet::Status vs include/polydet.h: mismatch for ERR_CAUSAL: expected -8, got -88",
                "PD_* aliases vs include/polydet.h: mismatch for PD_ERR_CAUSAL: expected -8, got -88",
                "missing top-level constant PolyDet::PD_SLOT_PUBLISHED: Integer",
            ),
        )

    def test_mismatched_enum_value_in_c_header_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "include/polydet.h",
            "    PD_OP_CHECKPOINT  = 7",
            "    PD_OP_CHECKPOINT  = 77",
        )
        self._assert_abi_fails(
            root,
            (
                "PD_OP_CHECKPOINT",
                "CHECKPOINT",
                "expected 77, got 7",
            ),
        )

    def test_missing_extern_in_ruby_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "ruby/lib/polydet.rb",
            '        extern "int32_t pd_buf_acquire(pd_arena_t* arena, uint32_t slot_id, uint32_t expected_gen)"\n',
            "",
        )
        self._assert_abi_fails(
            root,
            (
                "ruby/lib/polydet.rb Native extern vs include/polydet.h",
                "missing function pd_buf_acquire",
            ),
        )

    def test_altered_extern_signature_in_ruby_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "ruby/lib/polydet.rb",
            'extern "uint64_t pd_prng_next(uint64_t* state)"',
            'extern "uint64_t pd_prng_next(uint32_t* state)"',
        )
        self._assert_abi_fails(
            root,
            (
                "pd_prng_next",
                "param #0 mismatch",
                "uint64_t* state",
                "uint32_t* state",
            ),
        )

    def test_missing_cdef_prototype_in_python_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "python/polydet/_ffi.py",
            "const char* pd_strerror(int32_t err);\n",
            "",
        )
        self._assert_abi_fails(
            root,
            (
                "python/polydet/_ffi.py CDEF vs include/polydet.h",
                "missing function pd_strerror",
            ),
        )

    def test_altered_constant_in_c_header_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "include/polydet.h",
            '#define PD_MAGIC            0x50444554u /* "PDET" */',
            '#define PD_MAGIC            0x50444555u /* "PDEU" */',
        )
        self._assert_abi_fails(
            root,
            (
                "PD_MAGIC",
                "0x50444555",
                "0x50444554",
            ),
        )

    def test_altered_constant_in_python_ffi_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "python/polydet/_ffi.py",
            "PD_MAX_SLOTS = 4096",
            "PD_MAX_SLOTS = 2048",
        )
        self._assert_abi_fails(
            root,
            (
                "python/polydet/_ffi.py module constants vs include/polydet.h",
                "PD_MAX_SLOTS",
                "expected 4096, got 2048",
            ),
        )

    def test_altered_constant_in_ruby_and_rbs_fails(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "ruby/lib/polydet.rb",
            "  TAG_LEN = 32",
            "  TAG_LEN = 64",
        )
        self._replace_once(
            root / "ruby/sig/polydet.rbs",
            "  ABI_VERSION: Integer",
            "  ABI_VERSION: String",
        )
        self._assert_abi_fails(
            root,
            (
                "mismatch for TAG_LEN: expected 32, got 64",
                "mismatch for PD_TAG_LEN: expected 32, got 64",
                "PolyDet::ABI_VERSION type mismatch: expected 'Integer', got 'String'",
            ),
        )

    def test_cli_returns_nonzero_with_diagnostics_on_drift(self) -> None:
        root = self._make_synthetic_repo()
        self._replace_once(
            root / "ruby/lib/polydet.rb",
            '        extern "int32_t pd_arena_unlink(const char* name)"\n',
            "",
        )
        proc = subprocess.run(
            [sys.executable, str(ABI_CHECK_PATH), "--root", str(root)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("ABI parity FAILED", proc.stderr)
        self.assertIn("missing function pd_arena_unlink", proc.stderr)


if __name__ == "__main__":
    unittest.main()
