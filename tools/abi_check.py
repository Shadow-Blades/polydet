#!/usr/bin/env python3
"""Programmatic ABI parity checker across C header, Python CFFI, Ruby Fiddle, and RBS."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cffi import FFI

HEADER_REL_PATHS: tuple[str, ...] = (
    "include/polydet.h",
    "include/polydet_crc.h",
    "include/polydet_notify.h",
)

OPAQUE_STRUCT_TYPES: frozenset[str] = frozenset({"pd_fast_ring_t"})

REQUIRED_CONSTANTS: tuple[str, ...] = (
    "PD_MAGIC",
    "PD_TRACE_MAGIC",
    "PD_ABI_VERSION",
    "PD_MAX_DIMS",
    "PD_TAG_LEN",
    "PD_MAX_ACTORS",
    "PD_MAX_SLOTS",
    "PD_MIN_RING_CAP",
    "PD_CRC_PAGE_SIZE",
    "PD_FAST_RING_MAGIC",
    "PD_FAST_RING_MIN_CAP",
)

HEX_CONSTANT_NAMES: frozenset[str] = frozenset(
    {
        "PD_MAGIC",
        "PD_TRACE_MAGIC",
        "PD_FAST_RING_MAGIC",
        "MAGIC",
        "TRACE_MAGIC",
        "FAST_RING_MAGIC",
    }
)

# (c_enum_typedef, c_member_prefix, binding_enum_name)
ENUM_BINDING_SPECS: tuple[tuple[str, str, str], ...] = (
    ("pd_status_t", "PD_", "Status"),
    ("pd_dtype_t", "PD_DTYPE_", "DType"),
    ("pd_runtime_t", "PD_RUNTIME_", "Runtime"),
    ("pd_op_t", "PD_OP_", "Op"),
    ("pd_slot_state_t", "PD_SLOT_", "SlotState"),
)

# (c_struct_typedef, ruby_native_struct_name, rbs_snapshot_class_name)
STRUCT_BINDING_SPECS: tuple[tuple[str, str, str], ...] = (
    ("pd_buf_desc_t", "BufDescStruct", "BufferDesc"),
    ("pd_event_t", "EventStruct", "Event"),
    ("pd_arena_stats_t", "StatsStruct", "Stats"),
    ("pd_verify_report_t", "VerifyReportStruct", "VerifyReport"),
    ("pd_fast_msg_t", "FastMsgStruct", "FastMsg"),
)

# (ruby_class, field_name, c_struct_typedef, c_field_name)
RUBY_MANUAL_SLICE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("PolyDet::BufferDesc", "shape", "pd_buf_desc_t", "shape"),
    ("PolyDet::BufferDesc", "strides", "pd_buf_desc_t", "strides"),
    ("PolyDet::Event", "meta", "pd_event_t", "meta"),
    ("PolyDet::Event", "tag", "pd_event_t", "tag"),
    ("PolyDet::Event", "reserved", "pd_event_t", "reserved"),
    ("PolyDet::VerifyReport", "message", "pd_verify_report_t", "message"),
)

_C_INT_LITERAL_RE = re.compile(
    r"\b(0[xX][0-9A-Fa-f]+|0[bB][01]+|0[0-7]+|[0-9]+)(?:[uUlL]{1,3})?\b"
)
_C_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\*")
_ARRAY_SUFFIX_RE = re.compile(r"^(.*?)\s*\[([^\]]+)\]\s*$")

_C_ANONYMOUS_TYPE_KEYWORDS: frozenset[str] = frozenset(
    {
        "void",
        "char",
        "short",
        "int",
        "long",
        "float",
        "double",
        "signed",
        "unsigned",
        "const",
        "volatile",
        "restrict",
        "struct",
        "enum",
        "size_t",
        "ssize_t",
        "ptrdiff_t",
        "intptr_t",
        "uintptr_t",
    }
)


class ABIParseError(ValueError):
    """Raised when a target source file cannot be parsed cleanly."""


@dataclass(frozen=True)
class FieldSpec:
    """Normalized C struct field or parameter declaration."""

    c_type: str
    name: str | None
    array_dims: tuple[int, ...] = ()

    def canonical(self) -> str:
        dims = "".join(f"[{d}]" for d in self.array_dims)
        if self.name is None:
            return f"{self.c_type}{dims}"
        return f"{self.c_type} {self.name}{dims}"


@dataclass(frozen=True)
class EnumSpec:
    """Parsed C `typedef enum` declaration."""

    typedef_name: str
    tag_name: str | None
    members: dict[str, int]


@dataclass(frozen=True)
class StructSpec:
    """Parsed C `typedef struct` declaration."""

    typedef_name: str
    tag_name: str | None
    fields: list[FieldSpec]


@dataclass(frozen=True)
class FuncSpec:
    """Parsed C function prototype."""

    name: str
    return_type: str
    params: list[FieldSpec]

    def canonical(self) -> str:
        params_str = ", ".join(p.canonical() for p in self.params) if self.params else "void"
        return f"{self.return_type} {self.name}({params_str})"


@dataclass
class CABI:
    """Complete parsed C ABI surface from a header or CFFI CDEF."""

    constants: dict[str, int] = field(default_factory=dict)
    enums: dict[str, EnumSpec] = field(default_factory=dict)
    opaque_types: dict[str, str] = field(default_factory=dict)
    structs: dict[str, StructSpec] = field(default_factory=dict)
    functions: dict[str, FuncSpec] = field(default_factory=dict)
    duplicates: list[str] = field(default_factory=list)


@dataclass
class CCompilerLayout:
    """Ground-truth constants, enum values, struct sizes, and field offsets from C compiler."""

    constants: dict[str, int] = field(default_factory=dict)
    enum_values: dict[tuple[str, str], int] = field(default_factory=dict)
    struct_sizes: dict[str, int] = field(default_factory=dict)
    field_offsets: dict[tuple[str, str], int] = field(default_factory=dict)
    field_sizes: dict[tuple[str, str], int] = field(default_factory=dict)


@dataclass
class PythonBindings:
    """Parsed Python `_ffi.py` and `arena.py` declarations."""

    cdef_text: str
    cdef_abi: CABI
    constants: dict[str, int]
    enums: dict[str, dict[str, int]]


@dataclass
class RubyBindings:
    """Parsed Ruby `polydet.rb` constants, structs, externs, and Fiddle sizes."""

    constants: dict[str, int]
    pd_aliases: dict[str, int]
    enums: dict[str, dict[str, int]]
    structs: dict[str, list[FieldSpec]]
    externs: dict[str, FuncSpec]
    duplicate_externs: list[str]
    fiddle_layouts: dict[str, dict[str, Any]]
    manual_slices: dict[tuple[str, str], tuple[int, int]]
    parse_errors: list[str] = field(default_factory=list)


@dataclass
class RBSBindings:
    """Parsed `ruby/sig/polydet.rbs` constants, modules, and struct class readers."""

    top_constants: dict[str, str]
    modules: dict[str, dict[str, str]]
    class_readers: dict[str, set[str]]


@dataclass
class ABICheckResult:
    """Result of checking ABI parity across all layers of a repo root."""

    repo_root: Path
    errors: list[str] = field(default_factory=list)
    summary: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _format_int(name: str, value: int) -> str:
    if name in HEX_CONSTANT_NAMES or (value > 0xFFFF and name.endswith("MAGIC")):
        return f"0x{value:x} ({value})"
    return str(value)


def strip_c_comments(text: str) -> str:
    """Strip /* ... */ and // ... comments while preserving string/char literals and line breaks."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                cur = text[i]
                out.append(cur)
                i += 1
                if cur == "\\" and i < n:
                    out.append(text[i])
                    i += 1
                elif cur == quote:
                    break
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            out.append(" ")
            while i < n:
                if text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    i += 2
                    break
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _eval_int_ast(node: ast.AST, env: dict[str, int]) -> int:
    """Evaluate a restricted integer AST expression safely."""
    if isinstance(node, ast.Expression):
        return _eval_int_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ABIParseError(f"Unknown integer identifier {node.id!r}")
        return env[node.id]
    if isinstance(node, ast.UnaryOp):
        operand = _eval_int_ast(node.operand, env)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.Invert):
            return ~operand
        raise ABIParseError(f"Unsupported unary operator: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_int_ast(node.left, env)
        right = _eval_int_ast(node.right, env)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, (ast.Div, ast.FloorDiv)):
            return int(left / right) if isinstance(node.op, ast.Div) else left // right
        if isinstance(node.op, ast.LShift):
            return left << right
        if isinstance(node.op, ast.RShift):
            return left >> right
        if isinstance(node.op, ast.BitAnd):
            return left & right
        if isinstance(node.op, ast.BitOr):
            return left | right
        if isinstance(node.op, ast.BitXor):
            return left ^ right
        raise ABIParseError(f"Unsupported binary operator: {type(node.op).__name__}")
    raise ABIParseError(f"Unsupported integer expression node: {type(node).__name__}")


def parse_c_int(expr: str, env: dict[str, int] | None = None) -> int:
    """Parse a C constant integer expression (handling hex, octal, suffixes, and defined names)."""
    resolved_env = env or {}

    def _convert_lit(match: re.Match[str]) -> str:
        raw = match.group(1)
        if raw.startswith(("0x", "0X", "0b", "0B")):
            return raw
        if raw.startswith("0") and len(raw) > 1:
            return str(int(raw, 8))
        return raw

    cleaned = _C_INT_LITERAL_RE.sub(_convert_lit, expr.strip())
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ABIParseError(f"Invalid C integer expression {expr!r}: {exc}") from exc
    return _eval_int_ast(tree, resolved_env)


def _format_c_type(tokens: list[str]) -> str:
    """Format C type tokens consistently (e.g. `const char*`)."""
    parts: list[str] = []
    for tok in tokens:
        if tok == "*" and parts:
            parts[-1] = parts[-1] + "*"
        else:
            parts.append(tok)
    return " ".join(parts)


def parse_c_field(
    decl: str,
    constants: dict[str, int],
    *,
    allow_anonymous: bool = False,
) -> FieldSpec:
    """Parse a single C struct field or function parameter declaration."""
    dims_rev: list[int] = []
    head = " ".join(decl.strip().split())
    while True:
        match = _ARRAY_SUFFIX_RE.match(head)
        if not match:
            break
        head = match.group(1).strip()
        dims_rev.append(parse_c_int(match.group(2), constants))
    dims = tuple(reversed(dims_rev))

    tokens = _C_TOKEN_RE.findall(head)
    if not tokens:
        raise ABIParseError(f"Empty C field/parameter declaration: {decl!r}")
    if _C_TOKEN_RE.sub("", head).strip():
        raise ABIParseError(f"Unsupported syntax in C declaration: {decl!r}")

    last = tokens[-1]
    looks_like_type_only = (
        last == "*"
        or last in _C_ANONYMOUS_TYPE_KEYWORDS
        or last.endswith("_t")
        or (len(tokens) >= 2 and tokens[-2] in ("struct", "enum"))
    )
    if allow_anonymous and looks_like_type_only:
        return FieldSpec(c_type=_format_c_type(tokens), name=None, array_dims=dims)

    if last == "*" or len(tokens) < 2:
        raise ABIParseError(f"Missing field/parameter name in C declaration: {decl!r}")

    return FieldSpec(c_type=_format_c_type(tokens[:-1]), name=last, array_dims=dims)


def parse_c_prototype(
    decl: str,
    constants: dict[str, int],
    *,
    require_pd_api: bool | None = None,
) -> FuncSpec:
    """Parse a single C function prototype (without trailing semicolon)."""
    stmt = " ".join(decl.strip().split())
    has_pd_api = bool(re.match(r"^PD_API\b", stmt))
    if require_pd_api is True and not has_pd_api:
        raise ABIParseError(f"Public C prototype missing PD_API prefix: {stmt!r}")
    if require_pd_api is False and has_pd_api:
        raise ABIParseError(f"Unexpected PD_API macro inside declaration: {stmt!r}")
    if has_pd_api:
        stmt = re.sub(r"^PD_API\b\s*", "", stmt)

    open_idx = stmt.find("(")
    close_idx = stmt.rfind(")")
    if open_idx == -1 or close_idx == -1 or close_idx != len(stmt) - 1:
        raise ABIParseError(f"Malformed C function prototype: {decl!r}")

    head = stmt[:open_idx].strip()
    params_raw = stmt[open_idx + 1 : close_idx].strip()
    head_tokens = _C_TOKEN_RE.findall(head)
    if len(head_tokens) < 2 or head_tokens[-1] == "*" or _C_TOKEN_RE.sub("", head).strip():
        raise ABIParseError(f"Malformed return type or function name in prototype: {decl!r}")

    func_name = head_tokens[-1]
    return_type = _format_c_type(head_tokens[:-1])

    params: list[FieldSpec] = []
    if params_raw and params_raw != "void":
        for item in params_raw.split(","):
            params.append(parse_c_field(item, constants, allow_anonymous=True))

    return FuncSpec(name=func_name, return_type=return_type, params=params)


def _join_c_continuations(text: str) -> list[str]:
    lines = text.splitlines()
    joined: list[str] = []
    buf: list[str] = []
    for line in lines:
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            buf.append(stripped[:-1])
        elif buf:
            buf.append(line)
            joined.append(" ".join(buf))
            buf.clear()
        else:
            joined.append(line)
    if buf:
        joined.append(" ".join(buf))
    return joined


def _split_top_level_statements(text: str) -> list[str]:
    statements: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    paren_depth = 0
    for ch in text:
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                raise ABIParseError("Unbalanced closing brace '}' in C declarations")
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                raise ABIParseError("Unbalanced closing parenthesis ')' in C declarations")
        if ch == ";" and brace_depth == 0 and paren_depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf.clear()
        else:
            buf.append(ch)
    if brace_depth != 0 or paren_depth != 0:
        raise ABIParseError("Unclosed brace or parenthesis in C declarations")
    trailing = "".join(buf).strip()
    if trailing:
        raise ABIParseError(f"Trailing unterminated C declaration: {trailing!r}")
    return statements


def parse_c_declarations(
    text: str,
    *,
    require_pd_api: bool,
    source_name: str,
) -> CABI:
    """Parse C `#define` constants, `typedef enum`, `typedef struct`, and function prototypes."""
    cleaned = strip_c_comments(text)
    abi = CABI()

    # Stack entries indicate whether lines inside that #if/#ifdef/#ifndef block are skipped.
    cond_stack: list[bool] = []
    decl_lines: list[str] = []

    for line in _join_c_continuations(cleaned):
        stripped = line.strip()
        if stripped.startswith("#"):
            directive = stripped[1:].strip()
            if re.match(r"^(ifdef|ifndef|if)\b", directive):
                parent_skip = any(cond_stack)
                skip_here = (
                    parent_skip
                    or bool(re.match(r"^ifdef\s+__cplusplus\b", directive))
                    or bool(re.match(r"^ifndef\s+PD_API\b", directive))
                )
                cond_stack.append(skip_here)
            elif re.match(r"^else\b", directive):
                if cond_stack:
                    # Keep outer skip if nested; toggle only if the block was __cplusplus / PD_API skip.
                    cond_stack[-1] = any(cond_stack[:-1]) or cond_stack[-1]
            elif re.match(r"^endif\b", directive):
                if cond_stack:
                    cond_stack.pop()
            elif re.match(r"^define\b", directive) and not any(cond_stack):
                rest = directive[len("define") :].strip()
                m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$", rest)
                if not m:
                    raise ABIParseError(f"{source_name}: malformed #define directive: {stripped!r}")
                name, rhs = m.group(1), (m.group(2) or "").strip()
                if rhs:
                    try:
                        val = parse_c_int(rhs, abi.constants)
                    except ABIParseError:
                        if name in REQUIRED_CONSTANTS:
                            raise
                    else:
                        if name in abi.constants:
                            abi.duplicates.append(f"{source_name}: duplicate #define {name}")
                        abi.constants[name] = val
            continue

        if any(cond_stack):
            continue
        decl_lines.append(line)

    for stmt in _split_top_level_statements("\n".join(decl_lines)):
        norm = " ".join(stmt.split())
        enum_match = re.match(
            r"^typedef\s+enum(?:\s+([A-Za-z_][A-Za-z0-9_]*))?\s*\{(.*)\}\s*([A-Za-z_][A-Za-z0-9_]*)$",
            norm,
        )
        if enum_match:
            tag_name, body, typedef_name = enum_match.group(1), enum_match.group(2), enum_match.group(3)
            members: dict[str, int] = {}
            next_val = 0
            enum_env = dict(abi.constants)
            for item in body.split(","):
                entry = item.strip()
                if not entry:
                    continue
                if "=" in entry:
                    m_name, m_expr = entry.split("=", 1)
                    m_name = m_name.strip()
                    val = parse_c_int(m_expr.strip(), enum_env)
                else:
                    m_name = entry
                    val = next_val
                if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", m_name):
                    raise ABIParseError(f"{source_name}: invalid enumerator {entry!r} in {typedef_name}")
                if m_name in members:
                    abi.duplicates.append(f"{source_name}: duplicate enumerator {m_name} in {typedef_name}")
                members[m_name] = val
                enum_env[m_name] = val
                next_val = val + 1
            if typedef_name in abi.enums:
                abi.duplicates.append(f"{source_name}: duplicate enum typedef {typedef_name}")
            abi.enums[typedef_name] = EnumSpec(typedef_name=typedef_name, tag_name=tag_name, members=members)
            continue

        struct_match = re.match(
            r"^typedef\s+struct(?:\s+([A-Za-z_][A-Za-z0-9_]*))?\s*\{(.*)\}\s*([A-Za-z_][A-Za-z0-9_]*)$",
            norm,
        )
        if struct_match:
            tag_name, body, typedef_name = struct_match.group(1), struct_match.group(2), struct_match.group(3)
            if typedef_name in OPAQUE_STRUCT_TYPES and tag_name:
                if typedef_name in abi.opaque_types:
                    abi.duplicates.append(f"{source_name}: duplicate opaque type {typedef_name}")
                abi.opaque_types[typedef_name] = f"struct {tag_name}"
                continue
            fields: list[FieldSpec] = []
            for raw_field in body.split(";"):
                f_str = raw_field.strip()
                if not f_str:
                    continue
                fields.append(parse_c_field(f_str, abi.constants, allow_anonymous=False))
            if typedef_name in abi.structs:
                abi.duplicates.append(f"{source_name}: duplicate struct typedef {typedef_name}")
            abi.structs[typedef_name] = StructSpec(typedef_name=typedef_name, tag_name=tag_name, fields=fields)
            continue

        opaque_match = re.match(
            r"^typedef\s+struct\s+([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)$",
            norm,
        )
        if opaque_match:
            tag_name, typedef_name = opaque_match.group(1), opaque_match.group(2)
            abi.opaque_types[typedef_name] = f"struct {tag_name}"
            continue

        func = parse_c_prototype(norm, abi.constants, require_pd_api=require_pd_api)
        if func.name in abi.functions:
            abi.duplicates.append(f"{source_name}: duplicate prototype for {func.name}")
        abi.functions[func.name] = func

    return abi


def probe_c_compiler(header_paths: Path | list[Path] | tuple[Path, ...], header_abi: CABI) -> CCompilerLayout:
    """Compile and run a C11 probe against the public headers to get true compiler ABI layout."""
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not cc:
        raise ABIParseError("No C compiler ('cc' or 'gcc') found in PATH")

    headers = [header_paths] if isinstance(header_paths, Path) else list(header_paths)
    lines: list[str] = [
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdio.h>",
        *[f'#include "{hp.name}"' for hp in headers],
        "",
        "int main(void) {",
    ]
    for const_name, const_val in header_abi.constants.items():
        if const_val < 0:
            lines.append(f'    printf("CONST|{const_name}|%lld\\n", (long long)({const_name}));')
        else:
            lines.append(f'    printf("CONST|{const_name}|%llu\\n", (unsigned long long)({const_name}));')
    for typedef_name, enum_spec in header_abi.enums.items():
        for member in enum_spec.members:
            lines.append(f'    printf("ENUM|{typedef_name}|{member}|%lld\\n", (long long)({member}));')
    for struct_name, struct_spec in header_abi.structs.items():
        lines.append(f'    printf("STRUCT|{struct_name}|%zu\\n", sizeof({struct_name}));')
        for fld in struct_spec.fields:
            assert fld.name is not None
            lines.append(
                f'    printf("FIELD|{struct_name}|{fld.name}|%zu|%zu\\n", '
                f"offsetof({struct_name}, {fld.name}), sizeof((({struct_name} *)0)->{fld.name}));"
            )
    lines.extend(["    return 0;", "}"])
    c_src = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="polydet_abi_probe_") as tmpdir:
        tmp = Path(tmpdir)
        src_file = tmp / "abi_probe.c"
        bin_file = tmp / "abi_probe"
        src_file.write_text(c_src, encoding="utf-8")

        compile_res = subprocess.run(
            [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{headers[0].parent}", str(src_file), "-o", str(bin_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if compile_res.returncode != 0:
            raise ABIParseError(
                f"C compiler probe failed for {headers[0]}:\n{compile_res.stderr.strip() or compile_res.stdout.strip()}"
            )

        run_res = subprocess.run([str(bin_file)], capture_output=True, text=True, check=False)
        if run_res.returncode != 0:
            raise ABIParseError(f"C compiler probe binary exited {run_res.returncode}: {run_res.stderr.strip()}")

    layout = CCompilerLayout()
    for raw_line in run_res.stdout.splitlines():
        parts = raw_line.split("|")
        kind = parts[0]
        if kind == "CONST":
            layout.constants[parts[1]] = int(parts[2])
        elif kind == "ENUM":
            layout.enum_values[(parts[1], parts[2])] = int(parts[3])
        elif kind == "STRUCT":
            layout.struct_sizes[parts[1]] = int(parts[2])
        elif kind == "FIELD":
            layout.field_offsets[(parts[1], parts[2])] = int(parts[3])
            layout.field_sizes[(parts[1], parts[2])] = int(parts[4])
    return layout


def parse_python_bindings(ffi_path: Path, arena_path: Path | None) -> PythonBindings:
    """Parse `python/polydet/_ffi.py` (and `arena.py` enums) via Python AST."""
    ffi_tree = ast.parse(ffi_path.read_text(encoding="utf-8"), filename=str(ffi_path))

    cdef_text: str | None = None
    constants: dict[str, int] = {}
    enums: dict[str, dict[str, int]] = {}

    def _collect_enum_class(cls_node: ast.ClassDef, source_label: str) -> None:
        members: dict[str, int] = {}
        env = dict(constants)
        for item in cls_node.body:
            target_name: str | None = None
            val_node: ast.AST | None = None
            if isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance(item.targets[0], ast.Name):
                target_name = item.targets[0].id
                val_node = item.value
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.value is not None:
                target_name = item.target.id
                val_node = item.value
            if target_name and target_name.isupper() and val_node is not None:
                val = _eval_int_ast(val_node, env)
                members[target_name] = val
                env[target_name] = val
        if cls_node.name in enums:
            raise ABIParseError(f"Duplicate Python enum class {cls_node.name} in {source_label}")
        enums[cls_node.name] = members

    target_enum_names = {spec[2] for spec in ENUM_BINDING_SPECS}
    for node in ffi_tree.body:
        target_name: str | None = None
        val_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            target_name = node.target.id
            val_node = node.value
        if target_name == "CDEF" and val_node is not None:
            if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                cdef_text = val_node.value
            else:
                raise ABIParseError(f"{ffi_path}: CDEF must be a string literal")
        elif target_name and target_name.startswith("PD_") and val_node is not None:
            val = _eval_int_ast(val_node, constants)
            constants[target_name] = val
        elif isinstance(node, ast.ClassDef) and node.name in target_enum_names:
            _collect_enum_class(node, str(ffi_path))

    if cdef_text is None:
        raise ABIParseError(f"{ffi_path}: missing CDEF string assignment")

    if arena_path is not None and arena_path.is_file():
        arena_tree = ast.parse(arena_path.read_text(encoding="utf-8"), filename=str(arena_path))
        for node in arena_tree.body:
            if isinstance(node, ast.ClassDef) and node.name in target_enum_names:
                _collect_enum_class(node, str(arena_path))

    cdef_abi = parse_c_declarations(cdef_text, require_pd_api=False, source_name=str(ffi_path) + ":CDEF")
    return PythonBindings(cdef_text=cdef_text, cdef_abi=cdef_abi, constants=constants, enums=enums)


_RUBY_INSPECT_SCRIPT = r'''
require "json"
require "ripper"
require "fiddle"
require "fiddle/import"

path = ARGV.fetch(0)
src = File.read(path, encoding: "UTF-8")
sexp = Ripper.sexp(src)
if sexp.nil?
  puts JSON.generate({ "syntax_error" => true })
  exit 0
end

def unwrap_const_path(node)
  return nil unless node.is_a?(Array)
  case node[0]
  when :var_ref, :const_ref
    ident = node[1]
    return [ident[1]] if ident.is_a?(Array) && ident[0] == :@const
  when :const_path_ref
    left = unwrap_const_path(node[1])
    right = node[2]
    return left + [right[1]] if left && right.is_a?(Array) && right[0] == :@const
  end
  nil
end

def extract_string(node)
  return nil unless node.is_a?(Array) && node[0] == :string_literal
  content = node[1]
  return nil unless content.is_a?(Array) && content[0] == :string_content
  parts = []
  content[1..].each do |part|
    return nil unless part.is_a?(Array) && part[0] == :@tstring_content
    parts << part[1]
  end
  parts.join
end

def simplify_expr(node)
  return { "op" => "other" } unless node.is_a?(Array)
  case node[0]
  when :@int
    { "op" => "int", "raw" => node[1] }
  when :paren
    inner = node[1]
    inner = inner[0] if inner.is_a?(Array) && inner.length == 1 && inner[0].is_a?(Array)
    simplify_expr(inner)
  when :unary
    { "op" => "unary", "kind" => node[1].to_s, "arg" => simplify_expr(node[2]) }
  when :binary
    { "op" => "bin", "kind" => node[2].to_s, "left" => simplify_expr(node[1]), "right" => simplify_expr(node[3]) }
  when :var_ref, :const_path_ref
    cp = unwrap_const_path(node)
    cp ? { "op" => "const", "path" => cp } : { "op" => "other" }
  when :method_add_arg
    call_node = node[1]
    args_node = node[2]
    if call_node.is_a?(Array) && call_node[0] == :fcall && call_node[1][1] == "struct"
      if args_node.is_a?(Array) && args_node[0] == :arg_paren
        arg_list = args_node[1]
        if arg_list.is_a?(Array) && arg_list[0] == :args_add_block
          arr = arg_list[1][0]
          if arr.is_a?(Array) && arr[0] == :array && arr[1].is_a?(Array)
            fields = arr[1].map { |item| extract_string(item) }
            return { "op" => "struct", "fields" => fields } if fields.none?(&:nil?)
          end
        end
      end
    end
    { "op" => "other" }
  else
    { "op" => "other" }
  end
end

def extract_args(arg_paren)
  return [] unless arg_paren.is_a?(Array) && arg_paren[0] == :arg_paren
  blk = arg_paren[1]
  return [] unless blk.is_a?(Array) && blk[0] == :args_add_block
  blk[1] || []
end

def extract_ptr_slice(node)
  cur = node
  while cur.is_a?(Array)
    if cur[0] == :aref
      if cur[1].is_a?(Array) && cur[1][0] == :var_ref && cur[1][1][1] == "ptr"
        args = cur[2]
        if args.is_a?(Array) && args[0] == :args_add_block && args[1].length == 2
          return [simplify_expr(args[1][0]), simplify_expr(args[1][1])]
        end
      end
      return nil
    elsif cur[0] == :method_add_arg || cur[0] == :call
      cur = cur[1]
    else
      return nil
    end
  end
  nil
end

def extract_decode_c_string(node)
  return nil unless node.is_a?(Array) && node[0] == :method_add_arg
  call_node = node[1]
  return nil unless call_node.is_a?(Array) && call_node[0] == :call
  return nil unless call_node[3].is_a?(Array) && call_node[3][1] == "decode_c_string"
  args = extract_args(node[2])
  return nil unless args.length == 3
  [simplify_expr(args[1]), simplify_expr(args[2])]
end

constants = []
externs = []
manual_slices = []

walk = nil
walk = lambda do |node, scope|
  return unless node.is_a?(Array)
  case node[0]
  when :module
    cp = unwrap_const_path(node[1])
    new_scope = cp ? scope + cp : scope
    walk.call(node[2], new_scope)
  when :class
    cp = unwrap_const_path(node[1])
    new_scope = cp ? scope + cp : scope
    walk.call(node[3], new_scope)
  when :sclass
    walk.call(node[2], scope)
  when :defs
    if node[3].is_a?(Array) && node[3][1] == "from_struct"
      scope_name = scope.join("::")
      find_slices = nil
      find_slices = lambda do |n|
        return unless n.is_a?(Array)
        if n[0] == :assign && n[1].is_a?(Array) && n[1][0] == :var_field
          vname = n[1][1][1]
          if vname == "shape_all" || vname == "strides_all"
            slice = extract_ptr_slice(n[2])
            manual_slices << [scope_name, vname.sub(/_all\z/, ""), slice[0], slice[1]] if slice
          end
        elsif n[0] == :assoc_new && n[1].is_a?(Array)
          kname = nil
          if n[1][0] == :@label
            kname = n[1][1].sub(/:\z/, "")
          elsif n[1][0] == :symbol_literal && n[1][1].is_a?(Array) && n[1][1][1].is_a?(Array)
            kname = n[1][1][1][1]
          end
          if kname
            slice = extract_ptr_slice(n[2]) || extract_decode_c_string(n[2])
            manual_slices << [scope_name, kname, slice[0], slice[1]] if slice
          end
        end
        n.each { |c| find_slices.call(c) if c.is_a?(Array) }
      end
      find_slices.call(node[5])
    else
      walk.call(node[5], scope)
    end
  when :assign
    lhs = node[1]
    if lhs.is_a?(Array) && lhs[0] == :var_field && lhs[1].is_a?(Array) && lhs[1][0] == :@const
      constants << [scope.join("::"), lhs[1][1], simplify_expr(node[2])]
    else
      walk.call(node[2], scope)
    end
  when :command
    if node[1].is_a?(Array) && node[1][0] == :@ident && node[1][1] == "extern"
      arg_list = node[2]
      if arg_list.is_a?(Array) && arg_list[0] == :args_add_block
        sig = extract_string(arg_list[1][0])
        externs << [scope.join("::"), sig] if sig
      end
    else
      node.each { |c| walk.call(c, scope) if c.is_a?(Array) }
    end
  else
    node.each { |c| walk.call(c, scope) if c.is_a?(Array) }
  end
end

walk.call(sexp, [])

fiddle_layouts = {}
constants.each do |scope_str, cname, expr|
  next unless scope_str == "PolyDet::Native" && expr["op"] == "struct"
  fields = expr["fields"]
  begin
    mod = Module.new { extend Fiddle::Importer }
    st = mod.struct(fields)
    offsets = st.malloc.to_ptr.instance_variable_get(:@offset)
    fiddle_layouts[cname] = {
      "size" => st.size,
      "alignment" => st.alignment,
      "members" => st.members,
      "offsets" => offsets
    }
  rescue Exception => e
    fiddle_layouts[cname] = { "error" => "#{e.class}: #{e.message}" }
  end
end

puts JSON.generate({
  "syntax_error" => false,
  "constants" => constants,
  "externs" => externs,
  "manual_slices" => manual_slices,
  "fiddle_layouts" => fiddle_layouts
})
'''


def _eval_ruby_const_expr(
    expr: dict[str, Any],
    scope: str,
    scopes: dict[str, dict[str, int]],
) -> int | None:
    """Evaluate a simplified Ruby AST expression against resolved Ruby module scopes."""
    op = expr.get("op")
    if op == "int":
        raw = expr["raw"].replace("_", "")
        return int(raw, 0)
    if op == "unary":
        arg = _eval_ruby_const_expr(expr["arg"], scope, scopes)
        if arg is None:
            return None
        kind = expr["kind"]
        if kind == "-@":
            return -arg
        if kind == "+@":
            return +arg
        if kind == "~":
            return ~arg
        return None
    if op == "bin":
        left = _eval_ruby_const_expr(expr["left"], scope, scopes)
        right = _eval_ruby_const_expr(expr["right"], scope, scopes)
        if left is None or right is None:
            return None
        kind = expr["kind"]
        if kind == "+":
            return left + right
        if kind == "-":
            return left - right
        if kind == "*":
            return left * right
        if kind == "<<":
            return left << right
        if kind == ">>":
            return left >> right
        if kind == "&":
            return left & right
        if kind == "|":
            return left | right
        if kind == "^":
            return left ^ right
        return None
    if op == "const":
        path: list[str] = expr["path"]
        if len(path) == 1:
            return scopes.get(scope, {}).get(path[0])
        target_scope = f"{scope}::" + "::".join(path[:-1])
        if target_scope in scopes and path[-1] in scopes[target_scope]:
            return scopes[target_scope][path[-1]]
        joined = "::".join(path)
        for prefix in (f"{scope}::", "PolyDet::", ""):
            cand = f"{prefix}{'::'.join(path[:-1])}" if path[:-1] else prefix.rstrip(":")
            if cand in scopes and path[-1] in scopes[cand]:
                return scopes[cand][path[-1]]
        _ = joined
        return None
    return None


def parse_ruby_bindings(ruby_path: Path, header_constants: dict[str, int]) -> RubyBindings:
    """Parse `ruby/lib/polydet.rb` via Ruby Ripper AST and compute Fiddle struct layouts."""
    ruby_exe = shutil.which("ruby")
    if not ruby_exe:
        raise ABIParseError("No 'ruby' executable found in PATH")

    proc = subprocess.run(
        [ruby_exe, "-e", _RUBY_INSPECT_SCRIPT, str(ruby_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ABIParseError(f"Ruby inspector failed on {ruby_path}: {proc.stderr.strip()}")

    data = json.loads(proc.stdout)
    if data.get("syntax_error"):
        raise ABIParseError(f"Ruby syntax error while parsing {ruby_path}")

    scopes: dict[str, dict[str, int]] = {}
    structs: dict[str, list[FieldSpec]] = {}
    parse_errors: list[str] = []

    for scope_str, name, expr in data["constants"]:
        if scope_str == "PolyDet::Native" and expr.get("op") == "struct":
            try:
                structs[name] = [
                    parse_c_field(fld, header_constants, allow_anonymous=False)
                    for fld in expr["fields"]
                ]
            except ABIParseError as exc:
                parse_errors.append(f"{ruby_path}: {name}: {exc}")
            continue
        val = _eval_ruby_const_expr(expr, scope_str, scopes)
        if val is not None:
            scopes.setdefault(scope_str, {})[name] = val

    top_scope = scopes.get("PolyDet", {})
    constants = {k: v for k, v in top_scope.items() if not k.startswith("PD_")}
    pd_aliases = {k: v for k, v in top_scope.items() if k.startswith("PD_")}

    enums: dict[str, dict[str, int]] = {}
    for _, _, enum_name in ENUM_BINDING_SPECS:
        mod_scope = f"PolyDet::{enum_name}"
        if mod_scope in scopes:
            enums[enum_name] = dict(scopes[mod_scope])

    externs: dict[str, FuncSpec] = {}
    duplicate_externs: list[str] = []
    for scope_str, sig_str in data["externs"]:
        if scope_str != "PolyDet::Native":
            continue
        try:
            func = parse_c_prototype(sig_str, header_constants, require_pd_api=False)
        except ABIParseError as exc:
            parse_errors.append(f"{ruby_path}: extern {sig_str!r}: {exc}")
            continue
        if func.name in externs:
            duplicate_externs.append(f"{ruby_path}: duplicate extern for {func.name}")
        externs[func.name] = func

    manual_slices: dict[tuple[str, str], tuple[int, int]] = {}
    for scope_str, field_name, off_expr, len_expr in data["manual_slices"]:
        off_val = _eval_ruby_const_expr(off_expr, "PolyDet", scopes)
        len_val = _eval_ruby_const_expr(len_expr, "PolyDet", scopes)
        if off_val is not None and len_val is not None:
            manual_slices[(scope_str, field_name)] = (off_val, len_val)

    return RubyBindings(
        constants=constants,
        pd_aliases=pd_aliases,
        enums=enums,
        structs=structs,
        externs=externs,
        duplicate_externs=duplicate_externs,
        fiddle_layouts=data["fiddle_layouts"],
        manual_slices=manual_slices,
        parse_errors=parse_errors,
    )


def parse_rbs_bindings(rbs_path: Path) -> RBSBindings:
    """Parse `ruby/sig/polydet.rbs` constants, enum modules, and struct snapshot attributes."""
    lines = rbs_path.read_text(encoding="utf-8").splitlines()
    scope: list[str] = []
    top_constants: dict[str, str] = {}
    modules: dict[str, dict[str, str]] = {}
    class_readers: dict[str, set[str]] = {}

    enum_names = {spec[2] for spec in ENUM_BINDING_SPECS}
    struct_class_names = {spec[2] for spec in STRUCT_BINDING_SPECS}

    for lineno, raw_line in enumerate(lines, start=1):
        line = re.sub(r"#.*$", "", raw_line).strip()
        if not line:
            continue

        open_match = re.match(r"^(module|class|interface)\s+([A-Za-z_][A-Za-z0-9_:]*)", line)
        if open_match:
            name = open_match.group(2)
            scope.append(name)
            if scope == ["PolyDet", name] and name in enum_names:
                modules.setdefault(name, {})
            if scope == ["PolyDet", name] and name in struct_class_names:
                class_readers.setdefault(name, set())
            continue

        if line == "end":
            if not scope:
                raise ABIParseError(f"{rbs_path}:{lineno}: unexpected 'end'")
            scope.pop()
            continue

        const_match = re.match(r"^([A-Z][A-Z0-9_]*)\s*:\s*(.+)$", line)
        if const_match:
            cname, ctype = const_match.group(1), const_match.group(2).strip()
            if scope == ["PolyDet"]:
                top_constants[cname] = ctype
            elif len(scope) == 2 and scope[0] == "PolyDet" and scope[1] in enum_names:
                modules.setdefault(scope[1], {})[cname] = ctype
            continue

        reader_match = re.match(r"^attr_reader\s+([a-z_][a-z0-9_]*)\s*:", line)
        if reader_match and len(scope) == 2 and scope[0] == "PolyDet" and scope[1] in struct_class_names:
            class_readers.setdefault(scope[1], set()).add(reader_match.group(1))

    if scope:
        raise ABIParseError(f"{rbs_path}: unclosed RBS block(s): {'::'.join(scope)}")

    return RBSBindings(top_constants=top_constants, modules=modules, class_readers=class_readers)


def _compare_int_maps(
    errors: list[str],
    label: str,
    expected: dict[str, int],
    actual: dict[str, int],
) -> None:
    for key in sorted(set(expected) - set(actual)):
        errors.append(f"{label}: missing {key} (expected {_format_int(key, expected[key])})")
    for key in sorted(set(actual) - set(expected)):
        errors.append(f"{label}: unexpected extra {key} = {_format_int(key, actual[key])}")
    for key in sorted(set(expected) & set(actual)):
        if expected[key] != actual[key]:
            errors.append(
                f"{label}: mismatch for {key}: expected {_format_int(key, expected[key])}, "
                f"got {_format_int(key, actual[key])}"
            )


def _compare_fields(
    errors: list[str],
    label: str,
    expected: list[FieldSpec],
    actual: list[FieldSpec],
) -> None:
    if len(expected) != len(actual):
        errors.append(
            f"{label}: field count mismatch (expected {len(expected)}, got {len(actual)}): "
            f"expected={[f.canonical() for f in expected]}, actual={[f.canonical() for f in actual]}"
        )
        return
    for idx, (exp_f, act_f) in enumerate(zip(expected, actual)):
        if exp_f != act_f:
            errors.append(
                f"{label}: field #{idx} mismatch: expected {exp_f.canonical()!r}, got {act_f.canonical()!r}"
            )


def _compare_functions(
    errors: list[str],
    label: str,
    expected: dict[str, FuncSpec],
    actual: dict[str, FuncSpec],
) -> None:
    for fname in sorted(set(expected) - set(actual)):
        errors.append(f"{label}: missing function {fname}: expected `{expected[fname].canonical()}`")
    for fname in sorted(set(actual) - set(expected)):
        errors.append(f"{label}: unexpected extra function {fname}: `{actual[fname].canonical()}`")
    for fname in sorted(set(expected) & set(actual)):
        exp_fn = expected[fname]
        act_fn = actual[fname]
        if exp_fn.return_type != act_fn.return_type:
            errors.append(
                f"{label}: {fname} return type mismatch: expected {exp_fn.return_type!r}, got {act_fn.return_type!r}"
            )
        if len(exp_fn.params) != len(act_fn.params):
            errors.append(
                f"{label}: {fname} parameter count mismatch: expected {len(exp_fn.params)} "
                f"({exp_fn.canonical()}), got {len(act_fn.params)} ({act_fn.canonical()})"
            )
            continue
        for idx, (exp_p, act_p) in enumerate(zip(exp_fn.params, act_fn.params)):
            if exp_p != act_p:
                errors.append(
                    f"{label}: {fname} param #{idx} mismatch: expected {exp_p.canonical()!r}, "
                    f"got {act_p.canonical()!r}"
                )


def _verify_c_and_cffi_layouts(
    errors: list[str],
    header_abi: CABI,
    c_layout: CCompilerLayout,
    py: PythonBindings,
) -> None:
    """Verify C compiler values and cross-check CFFI sizeof/offsetof against C compiler."""
    for name, val in header_abi.constants.items():
        if name in c_layout.constants and c_layout.constants[name] != val:
            errors.append(
                f"include/polydet.h vs C compiler: constant {name} parsed={val}, compiled={c_layout.constants[name]}"
            )
    for typedef_name, enum_spec in header_abi.enums.items():
        for member, val in enum_spec.members.items():
            compiled = c_layout.enum_values.get((typedef_name, member))
            if compiled is not None and compiled != val:
                errors.append(
                    f"include/polydet.h vs C compiler: {typedef_name}.{member} parsed={val}, compiled={compiled}"
                )

    ffi_check = FFI()
    try:
        ffi_check.cdef(py.cdef_text)
    except Exception as exc:
        errors.append(f"python/polydet/_ffi.py: CFFI failed to parse CDEF: {exc}")
        return

    for struct_name, struct_spec in header_abi.structs.items():
        c_size = c_layout.struct_sizes.get(struct_name)
        try:
            ffi_size = ffi_check.sizeof(struct_name)
        except Exception as exc:
            errors.append(f"python/polydet/_ffi.py: CFFI sizeof({struct_name}) failed: {exc}")
            continue
        if c_size is not None and ffi_size != c_size:
            errors.append(
                f"python/polydet/_ffi.py CFFI vs C compiler: sizeof({struct_name}) "
                f"cffi={ffi_size} != c={c_size}"
            )
        try:
            ffi_fields = {fname: fld for fname, fld in ffi_check.typeof(struct_name).fields}
        except Exception as exc:
            errors.append(f"python/polydet/_ffi.py: CFFI typeof({struct_name}) failed: {exc}")
            continue

        for fld in struct_spec.fields:
            assert fld.name is not None
            key = (struct_name, fld.name)
            c_off = c_layout.field_offsets.get(key)
            c_fsize = c_layout.field_sizes.get(key)
            try:
                ffi_off = ffi_check.offsetof(struct_name, fld.name)
            except Exception as exc:
                errors.append(
                    f"python/polydet/_ffi.py: CFFI offsetof({struct_name}, {fld.name}) failed: {exc}"
                )
                continue
            if c_off is not None and ffi_off != c_off:
                errors.append(
                    f"python/polydet/_ffi.py CFFI vs C compiler: offsetof({struct_name}, {fld.name}) "
                    f"cffi={ffi_off} != c={c_off}"
                )
            if fld.name in ffi_fields:
                ffi_fsize = ffi_check.sizeof(ffi_fields[fld.name].type)
                if c_fsize is not None and ffi_fsize != c_fsize:
                    errors.append(
                        f"python/polydet/_ffi.py CFFI vs C compiler: sizeof({struct_name}.{fld.name}) "
                        f"cffi={ffi_fsize} != c={c_fsize}"
                    )


def _strip_prefix(member_name: str, prefix: str, context: str) -> str:
    if member_name.startswith(prefix):
        return member_name[len(prefix) :]
    raise ABIParseError(f"{context}: enum member {member_name!r} does not start with expected prefix {prefix!r}")


def _build_expected_enums(
    header_abi: CABI, errors: list[str]
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Build expected binding enums (Status/DType/Runtime/Op/SlotState) and flat PD_* enum map."""
    expected_enums: dict[str, dict[str, int]] = {}
    all_c_enum_members: dict[str, int] = {}

    for c_typedef, prefix, binding_name in ENUM_BINDING_SPECS:
        enum_spec = header_abi.enums.get(c_typedef)
        if enum_spec is None:
            errors.append(f"include/polydet.h: missing expected typedef enum {c_typedef}")
            continue
        mapped: dict[str, int] = {}
        for c_mem, val in enum_spec.members.items():
            all_c_enum_members[c_mem] = val
            try:
                short_name = _strip_prefix(c_mem, prefix, f"include/polydet.h ({c_typedef})")
            except ABIParseError as exc:
                errors.append(str(exc))
                continue
            mapped[short_name] = val
        expected_enums[binding_name] = mapped

    expected_c_typedefs = {spec[0] for spec in ENUM_BINDING_SPECS}
    for extra_enum in sorted(set(header_abi.enums) - expected_c_typedefs):
        errors.append(f"include/polydet.h: unmapped typedef enum {extra_enum}")

    return expected_enums, all_c_enum_members


def check_abi(repo_root: Path | None = None) -> ABICheckResult:
    """Verify full ABI parity across `polydet.h`, Python `_ffi.py`/`arena.py`, Ruby `polydet.rb`, and `polydet.rbs`."""
    root = (repo_root or Path(__file__).resolve().parents[1]).resolve()
    result = ABICheckResult(repo_root=root)
    errors = result.errors

    header_paths = [root / rel for rel in HEADER_REL_PATHS]
    py_ffi_path = root / "python" / "polydet" / "_ffi.py"
    py_arena_path = root / "python" / "polydet" / "arena.py"
    ruby_lib_path = root / "ruby" / "lib" / "polydet.rb"
    ruby_rbs_path = root / "ruby" / "sig" / "polydet.rbs"

    for required_file in (*header_paths, py_ffi_path, ruby_lib_path, ruby_rbs_path):
        if not required_file.is_file():
            errors.append(f"Missing required ABI file: {required_file}")
    if errors:
        return result

    # 1. Parse all public C headers (`include/polydet.h`, `polydet_crc.h`, `polydet_notify.h`)
    header_abi = CABI()
    for rel, hp in zip(HEADER_REL_PATHS, header_paths):
        try:
            part = parse_c_declarations(
                hp.read_text(encoding="utf-8"),
                require_pd_api=True,
                source_name=rel,
            )
        except ABIParseError as exc:
            errors.append(str(exc))
            return result
        errors.extend(part.duplicates)
        for cname, cval in part.constants.items():
            if cname in header_abi.constants:
                errors.append(f"{rel}: duplicate #define {cname}")
            header_abi.constants[cname] = cval
        for ename, espec in part.enums.items():
            if ename in header_abi.enums:
                errors.append(f"{rel}: duplicate typedef enum {ename}")
            header_abi.enums[ename] = espec
        for sname, sspec in part.structs.items():
            if sname in header_abi.structs:
                errors.append(f"{rel}: duplicate typedef struct {sname}")
            header_abi.structs[sname] = sspec
        for oname, otype in part.opaque_types.items():
            if oname not in header_abi.opaque_types:
                header_abi.opaque_types[oname] = otype
        for fname, fspec in part.functions.items():
            if fname in header_abi.functions:
                errors.append(f"{rel}: duplicate PD_API prototype {fname}")
            header_abi.functions[fname] = fspec

    for req_const in REQUIRED_CONSTANTS:
        if req_const not in header_abi.constants:
            errors.append(f"include/polydet*.h: missing required #define constant {req_const}")

    expected_enums, all_c_enum_members = _build_expected_enums(header_abi, errors)

    # 2. C compiler probe on public C headers
    c_layout: CCompilerLayout | None = None
    try:
        c_layout = probe_c_compiler(header_paths, header_abi)
    except ABIParseError as exc:
        errors.append(str(exc))

    # 3. Parse & verify Python bindings (`python/polydet/_ffi.py` + `arena.py`)
    try:
        py = parse_python_bindings(py_ffi_path, py_arena_path if py_arena_path.is_file() else None)
    except ABIParseError as exc:
        errors.append(str(exc))
        py = None

    if py is not None:
        errors.extend(py.cdef_abi.duplicates)
        _compare_int_maps(errors, "python/polydet/_ffi.py module constants vs include/polydet.h", header_abi.constants, py.constants)
        _compare_int_maps(errors, "python/polydet/_ffi.py CDEF #defines vs include/polydet.h", header_abi.constants, py.cdef_abi.constants)

        # CDEF enums vs header enums
        for c_typedef, exp_enum in header_abi.enums.items():
            act_enum = py.cdef_abi.enums.get(c_typedef)
            if act_enum is None:
                errors.append(f"python/polydet/_ffi.py CDEF: missing typedef enum {c_typedef}")
            else:
                _compare_int_maps(errors, f"python/polydet/_ffi.py CDEF enum {c_typedef}", exp_enum.members, act_enum.members)
        for extra_enum in sorted(set(py.cdef_abi.enums) - set(header_abi.enums)):
            errors.append(f"python/polydet/_ffi.py CDEF: unexpected extra enum {extra_enum}")

        # Python IntEnums (Status, DType, Runtime, Op, SlotState)
        for enum_name, exp_members in expected_enums.items():
            act_members = py.enums.get(enum_name)
            if act_members is None:
                errors.append(f"Python bindings: missing enum class {enum_name}")
            else:
                _compare_int_maps(errors, f"Python {enum_name} vs include/polydet.h", exp_members, act_members)

        # CDEF opaque types
        if header_abi.opaque_types != py.cdef_abi.opaque_types:
            errors.append(
                f"python/polydet/_ffi.py CDEF opaque types mismatch: "
                f"expected={header_abi.opaque_types}, got={py.cdef_abi.opaque_types}"
            )

        # CDEF structs field-for-field
        for struct_name, exp_struct in header_abi.structs.items():
            act_struct = py.cdef_abi.structs.get(struct_name)
            if act_struct is None:
                errors.append(f"python/polydet/_ffi.py CDEF: missing struct {struct_name}")
            else:
                _compare_fields(errors, f"python/polydet/_ffi.py CDEF {struct_name}", exp_struct.fields, act_struct.fields)
        for extra_struct in sorted(set(py.cdef_abi.structs) - set(header_abi.structs)):
            errors.append(f"python/polydet/_ffi.py CDEF: unexpected extra struct {extra_struct}")

        # CDEF functions function-for-function
        _compare_functions(
            errors,
            "python/polydet/_ffi.py CDEF vs include/polydet.h",
            header_abi.functions,
            py.cdef_abi.functions,
        )

        # C compiler sizeof/offsetof vs CFFI sizeof/offsetof
        if c_layout is not None:
            _verify_c_and_cffi_layouts(errors, header_abi, c_layout, py)

    # 4. Parse & verify Ruby bindings (`ruby/lib/polydet.rb`)
    try:
        rb = parse_ruby_bindings(ruby_lib_path, header_abi.constants)
    except ABIParseError as exc:
        errors.append(str(exc))
        rb = None

    if rb is not None:
        errors.extend(rb.parse_errors)
        errors.extend(rb.duplicate_externs)

        expected_rb_consts = {_strip_prefix(k, "PD_", "include/polydet.h"): v for k, v in header_abi.constants.items()}
        _compare_int_maps(errors, "ruby/lib/polydet.rb PolyDet constants vs include/polydet.h", expected_rb_consts, rb.constants)

        for enum_name, exp_members in expected_enums.items():
            act_members = rb.enums.get(enum_name)
            if act_members is None:
                errors.append(f"ruby/lib/polydet.rb: missing module PolyDet::{enum_name}")
            else:
                _compare_int_maps(errors, f"ruby/lib/polydet.rb PolyDet::{enum_name} vs include/polydet.h", exp_members, act_members)

        expected_pd_aliases = dict(header_abi.constants)
        expected_pd_aliases.update(all_c_enum_members)
        _compare_int_maps(errors, "ruby/lib/polydet.rb PD_* aliases vs include/polydet.h", expected_pd_aliases, rb.pd_aliases)

        expected_rb_struct_names = {spec[1] for spec in STRUCT_BINDING_SPECS}
        for c_struct_name, rb_struct_name, _ in STRUCT_BINDING_SPECS:
            exp_struct = header_abi.structs.get(c_struct_name)
            if exp_struct is None:
                errors.append(f"include/polydet.h: missing expected struct {c_struct_name}")
                continue
            act_fields = rb.structs.get(rb_struct_name)
            if act_fields is None:
                errors.append(f"ruby/lib/polydet.rb: missing Native::{rb_struct_name}")
                continue
            _compare_fields(errors, f"ruby/lib/polydet.rb Native::{rb_struct_name} vs {c_struct_name}", exp_struct.fields, act_fields)

            fiddle_info = rb.fiddle_layouts.get(rb_struct_name)
            if fiddle_info is None:
                errors.append(f"ruby/lib/polydet.rb: missing Fiddle layout for {rb_struct_name}")
            elif "error" in fiddle_info:
                errors.append(f"ruby/lib/polydet.rb: Fiddle failed on Native::{rb_struct_name}: {fiddle_info['error']}")
            elif c_layout is not None:
                c_size = c_layout.struct_sizes.get(c_struct_name)
                if c_size is not None and fiddle_info["size"] != c_size:
                    errors.append(
                        f"ruby/lib/polydet.rb Native::{rb_struct_name} vs C compiler: "
                        f"sizeof fiddle={fiddle_info['size']} != c={c_size}"
                    )
                exp_names = [f.name for f in exp_struct.fields]
                if fiddle_info["members"] != exp_names:
                    errors.append(
                        f"ruby/lib/polydet.rb Native::{rb_struct_name} members mismatch: "
                        f"expected={exp_names}, got={fiddle_info['members']}"
                    )
                elif isinstance(fiddle_info.get("offsets"), list) and len(fiddle_info["offsets"]) == len(exp_names):
                    for fname, rb_off in zip(exp_names, fiddle_info["offsets"]):
                        assert fname is not None
                        c_off = c_layout.field_offsets.get((c_struct_name, fname))
                        if c_off is not None and rb_off != c_off:
                            errors.append(
                                f"ruby/lib/polydet.rb Native::{rb_struct_name} vs C compiler: "
                                f"offsetof({c_struct_name}, {fname}) fiddle={rb_off} != c={c_off}"
                            )

        for extra_rb_struct in sorted(set(rb.structs) - expected_rb_struct_names):
            errors.append(f"ruby/lib/polydet.rb: unexpected extra Native struct {extra_rb_struct}")

        if c_layout is not None:
            for rb_cls, rb_field, c_struct_name, c_field_name in RUBY_MANUAL_SLICE_SPECS:
                actual_slice = rb.manual_slices.get((rb_cls, rb_field))
                if actual_slice is None:
                    errors.append(
                        f"ruby/lib/polydet.rb: missing manual slice for {rb_cls}.from_struct ({rb_field})"
                    )
                    continue
                exp_off = c_layout.field_offsets.get((c_struct_name, c_field_name))
                exp_len = c_layout.field_sizes.get((c_struct_name, c_field_name))
                if exp_off is not None and exp_len is not None and actual_slice != (exp_off, exp_len):
                    errors.append(
                        f"ruby/lib/polydet.rb: {rb_cls}.from_struct {rb_field} slice "
                        f"(offset={actual_slice[0]}, len={actual_slice[1]}) != C compiler "
                        f"{c_struct_name}.{c_field_name} (offset={exp_off}, len={exp_len})"
                    )

        _compare_functions(
            errors,
            "ruby/lib/polydet.rb Native extern vs include/polydet.h",
            header_abi.functions,
            rb.externs,
        )

    # 5. Parse & verify Ruby RBS signatures (`ruby/sig/polydet.rbs`)
    try:
        rbs = parse_rbs_bindings(ruby_rbs_path)
    except ABIParseError as exc:
        errors.append(str(exc))
        rbs = None

    if rbs is not None:
        expected_rbs_top_names = {
            *{_strip_prefix(k, "PD_", "include/polydet.h") for k in header_abi.constants},
            *header_abi.constants.keys(),
            *all_c_enum_members.keys(),
        }
        actual_rbs_int_consts = {
            k: t for k, t in rbs.top_constants.items() if t == "Integer" or k in expected_rbs_top_names
        }
        for name in sorted(expected_rbs_top_names - set(actual_rbs_int_consts)):
            errors.append(f"ruby/sig/polydet.rbs: missing top-level constant PolyDet::{name}: Integer")
        for name in sorted(set(actual_rbs_int_consts) - expected_rbs_top_names):
            errors.append(f"ruby/sig/polydet.rbs: unexpected top-level Integer constant PolyDet::{name}")
        for name in sorted(expected_rbs_top_names & set(actual_rbs_int_consts)):
            if actual_rbs_int_consts[name] != "Integer":
                errors.append(
                    f"ruby/sig/polydet.rbs: PolyDet::{name} type mismatch: expected 'Integer', "
                    f"got {actual_rbs_int_consts[name]!r}"
                )

        for enum_name, exp_members in expected_enums.items():
            act_mod = rbs.modules.get(enum_name)
            if act_mod is None:
                errors.append(f"ruby/sig/polydet.rbs: missing module PolyDet::{enum_name}")
                continue
            rbs_enum_consts = {
                k: t for k, t in act_mod.items() if t == "Integer" or k in exp_members
            }
            for mname in sorted(set(exp_members) - set(rbs_enum_consts)):
                errors.append(f"ruby/sig/polydet.rbs: missing PolyDet::{enum_name}::{mname}: Integer")
            for mname in sorted(set(rbs_enum_consts) - set(exp_members)):
                errors.append(
                    f"ruby/sig/polydet.rbs: unexpected Integer constant PolyDet::{enum_name}::{mname}"
                )
            for mname in sorted(set(exp_members) & set(rbs_enum_consts)):
                if rbs_enum_consts[mname] != "Integer":
                    errors.append(
                        f"ruby/sig/polydet.rbs: PolyDet::{enum_name}::{mname} type mismatch: "
                        f"expected 'Integer', got {rbs_enum_consts[mname]!r}"
                    )

        for c_struct_name, _, rbs_cls in STRUCT_BINDING_SPECS:
            exp_struct = header_abi.structs.get(c_struct_name)
            if exp_struct is None:
                continue
            readers = rbs.class_readers.get(rbs_cls)
            if readers is None:
                errors.append(f"ruby/sig/polydet.rbs: missing class PolyDet::{rbs_cls}")
                continue
            for fld in exp_struct.fields:
                assert fld.name is not None
                if fld.name not in readers:
                    errors.append(
                        f"ruby/sig/polydet.rbs: PolyDet::{rbs_cls} missing attr_reader {fld.name} "
                        f"(from {c_struct_name})"
                    )

    result.summary = {
        "constants": len(header_abi.constants),
        "enums": len(header_abi.enums),
        "enum_members": sum(len(e.members) for e in header_abi.enums.values()),
        "structs": len(header_abi.structs),
        "struct_fields": sum(len(s.fields) for s in header_abi.structs.values()),
        "functions": len(header_abi.functions),
    }
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on full ABI parity and 1 on any drift."""
    parser = argparse.ArgumentParser(description="Verify PolyDet ABI parity across C, Python, Ruby, and RBS.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory (defaults to parent of tools/).",
    )
    args = parser.parse_args(argv)

    res = check_abi(args.root)
    if res.ok:
        s = res.summary
        print(
            "ABI parity OK: "
            f"{s['constants']} constants, "
            f"{s['enums']} enums ({s['enum_members']} members), "
            f"{s['structs']} structs ({s['struct_fields']} fields), "
            f"{s['functions']} PD_API functions verified across C, Python CFFI, Ruby Fiddle, and RBS."
        )
        return 0

    print(f"ABI parity FAILED ({len(res.errors)} error(s)):", file=sys.stderr)
    for err in res.errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
