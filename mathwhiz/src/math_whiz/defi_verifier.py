"""Real EVM Verification, Scope Resolution, Slither Static Pass & Closed-Loop Foundry PoC Synthesizer.

Turns static Z3/regex leads into real, compiling, executed `forge test` exploits against cloned
Foundry smart-contract repositories:
  1. Toolchain resolution (`forge`, `cast`, `anvil`, `slither`, `solc`) with Windows PATH fallbacks.
  2. Scope-aware target discovery (`scope.txt` / `in-scope.txt` / `foundry.toml` / `src/` / `contracts/`).
  3. Slither AST/dataflow detector pass (`slither --json -`) with informational-noise filtering.
  4. Anti-cheat PoC validator rejecting `vm.store`, privileged `vm.prank(owner)`, and zero-interaction tests.
  5. Iterative LLM + `forge test` exploit synthesis & compiler/trace repair loop.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Sequence

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_DEFAULT_SKIP_PARTS = frozenset(
    {"node_modules", "lib", ".git", "out", "cache", "artifacts", "test", "tests", "script", "scripts", "mock", "mocks"}
)
_NOISE_SLITHER_DETECTORS = frozenset(
    {
        "solc-version",
        "pragma",
        "naming-convention",
        "dead-code",
        "constable-states",
        "immutable-states",
        "similar-names",
        "too-many-digits",
        "low-level-calls",
        "assembly",
        "timestamp",
        "block-timestamp",
        "external-function",
        "boolean-cst",
        "redundant-statements",
    }
)
_ADMIN_PRANK_RE = re.compile(
    r"vm\.(?:startPrank|prank)\s*\(\s*(?:owner|admin|gov(?:ernance)?|deployer|multisig|timelock|treasury|controller|manager|guardian|curator|minter|pauser|authorized)\b",
    flags=re.IGNORECASE,
)


def _find_binary(name: str) -> str | None:
    """Resolve a CLI binary across PATH, `~/.foundry/bin`, and the active Python Scripts dir."""
    found = shutil.which(name)
    if found:
        return found
    py_dir = Path(sys.executable).resolve().parent
    suffixes = (".exe", ".cmd", "") if sys.platform == "win32" else ("",)
    candidates: list[Path] = []
    for folder in (Path.home() / ".foundry" / "bin", py_dir, py_dir / "Scripts"):
        for suf in suffixes:
            candidates.append(folder / f"{name}{suf}")
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def get_defi_toolchain_status() -> dict[str, Any]:
    """Inspect installed Solidity compilation, static-analysis, and EVM testing tools."""
    forge_bin = _find_binary("forge")
    cast_bin = _find_binary("cast")
    anvil_bin = _find_binary("anvil")
    solc_bin = _find_binary("solc")
    slither_bin = _find_binary("slither")
    solc_select_bin = _find_binary("solc-select")
    return {
        "forge": forge_bin,
        "cast": cast_bin,
        "anvil": anvil_bin,
        "solc": solc_bin,
        "solc_select": solc_select_bin,
        "slither": slither_bin,
        "ready_for_foundry": bool(forge_bin),
        "ready_for_slither": bool(slither_bin and solc_bin),
    }


def _subprocess_env(repo_dir: Path | None = None) -> dict[str, str]:
    """Build a child-process environment ensuring `.foundry/bin` and Python Scripts are on PATH."""
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    extra_dirs = [
        str(Path.home() / ".foundry" / "bin"),
        str(Path(sys.executable).resolve().parent),
        str(Path(sys.executable).resolve().parent / "Scripts"),
    ]
    cur_path = env.get("PATH", "")
    missing = [d for d in extra_dirs if d and d not in cur_path and Path(d).is_dir()]
    if missing:
        env["PATH"] = os.pathsep.join([*missing, cur_path]) if cur_path else os.pathsep.join(missing)
    if repo_dir is not None:
        solc_ver = detect_repo_solc_version(repo_dir)
        if solc_ver and not env.get("SOLC_VERSION"):
            env["SOLC_VERSION"] = solc_ver
    return env


def detect_repo_solc_version(repo_dir: str | Path) -> str:
    """Infer target `solc` version from `foundry.toml` if explicitly pinned."""
    toml = Path(repo_dir) / "foundry.toml"
    if not toml.is_file():
        return ""
    try:
        txt = toml.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    m = re.search(r"^\s*(?:solc|solc_version)\s*=\s*[\"']([0-9]+\.[0-9]+\.[0-9]+)[\"']", txt, flags=re.MULTILINE)
    return m.group(1) if m else ""


def _read_foundry_src_dir(repo_dir: Path) -> str:
    toml = repo_dir / "foundry.toml"
    if not toml.is_file():
        return ""
    try:
        txt = toml.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    m = re.search(r"^\s*src\s*=\s*[\"']([^\"']+)[\"']", txt, flags=re.MULTILINE)
    return m.group(1).strip().strip("/\\") if m else ""


def _read_foundry_test_dir(repo_dir: Path) -> str:
    toml = repo_dir / "foundry.toml"
    if not toml.is_file():
        return "test"
    try:
        txt = toml.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return "test"
    m = re.search(r"^\s*test\s*=\s*[\"']([^\"']+)[\"']", txt, flags=re.MULTILINE)
    return (m.group(1).strip().strip("/\\") if m else "") or "test"


def _resolve_foundry_root(repo_dir: Path) -> Path | None:
    """Locate `foundry.toml` at `repo_dir` or 1–2 nested levels deep (standard Sherlock/Cantina layout)."""
    if (repo_dir / "foundry.toml").is_file():
        return repo_dir
    for pat in ("*/foundry.toml", "*/*/foundry.toml"):
        for cand in sorted(repo_dir.glob(pat)):
            low_parts = {p.lower() for p in cand.relative_to(repo_dir).parts[:-1]}
            if low_parts & _DEFAULT_SKIP_PARTS:
                continue
            return cand.parent
    return None


def _parse_readme_audit_scope(root: Path, *, max_files: int = 250) -> list[Path]:
    """Extract `.sol` files listed under `# Audit scope` / `## Scope` in `README.md`."""
    readme = root / "README.md"
    if not readme.is_file():
        return []
    try:
        lines = readme.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    in_scope_sec = False
    listed: list[Path] = []
    seen: set[Path] = set()
    root_res = root.resolve()
    for raw in lines:
        s = raw.strip()
        if re.match(r"^#{1,3}\s+", s):
            heading = s.lower()
            if "scope" in heading and "out of scope" not in heading:
                in_scope_sec = True
                continue
            if in_scope_sec:
                break
        if not in_scope_sec:
            continue
        for cand_txt in re.findall(r"([A-Za-z0-9_./-]+\.sol)", s):
            rel = cand_txt.lstrip("./\\")
            cand = (root / rel).resolve()
            try:
                cand.relative_to(root_res)
            except ValueError:
                continue
            if cand.is_file() and cand not in seen:
                seen.add(cand)
                listed.append(cand)
            if len(listed) >= max_files:
                return listed
    return listed


def discover_repo_scope(
    target_path: str | Path,
    *,
    include_tests: bool = False,
    max_files: int = 250,
) -> dict[str, Any]:
    """Resolve in-scope `.sol` files from `scope.txt`, `README.md` Audit scope, or Foundry source trees."""
    root = Path(target_path)
    if not root.exists():
        raise FileNotFoundError(f"Audit target does not exist: {target_path}")

    if root.is_file():
        return {"files": [root], "scope_source": "single_file", "is_foundry": False, "foundry_root": ""}

    foundry_root = _resolve_foundry_root(root)
    is_foundry = foundry_root is not None
    foundry_root_str = str(foundry_root.resolve()) if foundry_root else ""

    for scope_name in ("scope.txt", "in-scope.txt", "audit-scope.txt", ".scope"):
        sp = root / scope_name
        if not sp.is_file():
            continue
        listed: list[Path] = []
        seen: set[Path] = set()
        for raw_line in sp.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = re.sub(r"^(?:[-*]|\d+\.)\s+", "", raw_line.strip())
            if not line or line.startswith(("#", "//")):
                continue
            cand_txt = line.split()[0].strip("`'\"").lstrip("./\\")
            if not cand_txt.lower().endswith(".sol"):
                continue
            cand = (root / cand_txt).resolve()
            try:
                cand.relative_to(root.resolve())
            except ValueError:
                continue
            if cand.is_file() and cand not in seen:
                seen.add(cand)
                listed.append(cand)
            if len(listed) >= max_files:
                break
        if listed:
            return {
                "files": listed,
                "scope_source": scope_name,
                "is_foundry": is_foundry,
                "foundry_root": foundry_root_str,
            }

    readme_scope = _parse_readme_audit_scope(root, max_files=max_files)
    if readme_scope:
        return {
            "files": readme_scope,
            "scope_source": "README.md",
            "is_foundry": is_foundry,
            "foundry_root": foundry_root_str,
        }

    skip_parts = {"node_modules", "lib", ".git", "out", "cache", "artifacts"}
    if not include_tests:
        skip_parts.update({"test", "tests", "script", "scripts", "mock", "mocks"})

    code_base = foundry_root or root
    search_roots: list[Path] = []
    toml_src = _read_foundry_src_dir(code_base)
    if toml_src and (code_base / toml_src).is_dir():
        search_roots.append(code_base / toml_src)
    elif (code_base / "src").is_dir() and not include_tests:
        search_roots.append(code_base / "src")
    elif (code_base / "contracts").is_dir() and not include_tests:
        search_roots.append(code_base / "contracts")
    else:
        search_roots.append(code_base)

    sol_files: list[Path] = []
    seen_files: set[Path] = set()
    for base_dir in search_roots:
        for p in sorted(base_dir.rglob("*.sol")):
            low_parts = {part.lower() for part in p.parts}
            if low_parts & skip_parts:
                continue
            rp = p.resolve()
            if rp not in seen_files:
                seen_files.add(rp)
                sol_files.append(p)
            if len(sol_files) >= max_files:
                break
        if len(sol_files) >= max_files:
            break

    return {
        "files": sol_files,
        "scope_source": f"dir:{search_roots[0].name}",
        "is_foundry": is_foundry,
        "foundry_root": foundry_root_str,
    }


def ensure_bounty_repo_dependencies(
    repo_dir: str | Path,
    *,
    timeout_s: float = 120.0,
    create_hardhat_shim: bool = True,
) -> dict[str, Any]:
    """Install missing Foundry submodules, Soldeer deps, or npm packages and optional Hardhat->Foundry shim."""
    root_in = Path(repo_dir).resolve()
    if not root_in.is_dir():
        return {"ok": False, "reason": "not_a_directory", "actions": []}

    root = _resolve_foundry_root(root_in) or root_in
    env = _subprocess_env(root)
    tools = get_defi_toolchain_status()
    forge_bin = tools.get("forge")
    actions: list[str] = []
    notes: list[str] = []

    # 1. Initialize empty git submodules (`lib/*`) when `.gitmodules` exists
    git_root = root if (root / ".gitmodules").is_file() else (root_in if (root_in / ".gitmodules").is_file() else None)
    if git_root is not None:
        lib_dir = git_root / "lib"
        needs_submod = not lib_dir.is_dir() or not any(lib_dir.rglob("*.sol"))
        if needs_submod:
            rc, out, err = _run_subprocess(
                ["git", "submodule", "update", "--init", "--recursive", "--depth", "1"],
                cwd=git_root,
                timeout_s=timeout_s,
                env=env,
            )
            actions.append("git_submodule")
            if rc != 0:
                notes.append(f"submodule: {(err or out).strip()[:180]}")

    # 2. Install Foundry Soldeer dependencies when `[soldeer]` / `[dependencies]` present
    toml_path = root / "foundry.toml"
    if toml_path.is_file() and forge_bin:
        toml_txt = toml_path.read_text(encoding="utf-8", errors="ignore")
        if "[soldeer]" in toml_txt or "[dependencies]" in toml_txt:
            deps_dir = root / "dependencies"
            if not deps_dir.is_dir() or not any(deps_dir.rglob("*.sol")):
                rc, out, err = _run_subprocess(
                    [forge_bin, "soldeer", "install"],
                    cwd=root,
                    timeout_s=timeout_s,
                    env=env,
                )
                actions.append("forge_soldeer")
                if rc != 0:
                    notes.append(f"soldeer: {(err or out).strip()[:180]}")

    # 3. Install npm packages when `package.json` exists without `node_modules`
    pkg_root = root if (root / "package.json").is_file() else (root_in if (root_in / "package.json").is_file() else None)
    if pkg_root is not None and not (pkg_root / "node_modules").is_dir():
        npm_bin = _find_binary("npm")
        if npm_bin:
            rc, out, err = _run_subprocess(
                [npm_bin, "install", "--ignore-scripts", "--no-audit", "--no-fund", "--legacy-peer-deps"],
                cwd=pkg_root,
                timeout_s=max(timeout_s, 150.0),
                env=env,
            )
            actions.append("npm_install")
            if rc != 0:
                notes.append(f"npm: {(err or out).strip()[:180]}")

    # 4. If Hardhat/npm repo has `contracts/` + `node_modules/` without `foundry.toml`, add git-excluded shim
    if (
        create_hardhat_shim
        and _resolve_foundry_root(root_in) is None
        and (root_in / "contracts").is_dir()
        and (root_in / "node_modules").is_dir()
    ):
        shim_toml = root_in / "foundry.toml"
        if not shim_toml.is_file():
            shim_toml.write_text(
                '[profile.default]\nsrc = "contracts"\nout = "out"\ntest = "test_mw_forge"\nlibs = ["node_modules", "lib"]\nauto_detect_solc = true\n',
                encoding="utf-8",
            )
            excl = root_in / ".git" / "info" / "exclude"
            if excl.parent.is_dir():
                prev_excl = excl.read_text(encoding="utf-8", errors="ignore") if excl.is_file() else ""
                adds = [ln for ln in ("foundry.toml", "test_mw_forge/", "out/", "cache/") if ln not in prev_excl]
                if adds:
                    excl.write_text((prev_excl.rstrip() + "\n" + "\n".join(adds) + "\n").lstrip(), encoding="utf-8")
            actions.append("hardhat_foundry_shim")

    return {
        "ok": len(notes) == 0,
        "repo_dir": str(root_in),
        "actions": actions,
        "notes": notes,
    }


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    """Terminate `proc` and any descendant child processes holding inherited stdio pipes."""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW,
                timeout=5.0,
            )
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def _run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: Path,
    timeout_s: float = 60.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_CREATE_NO_WINDOW,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except Exception as exc:
        return -1, "", str(exc)

    try:
        out, err = proc.communicate(timeout=timeout_s)
        rc = 0 if proc.returncode is None else int(proc.returncode)
        return rc, out or "", err or ""
    except subprocess.TimeoutExpired as exc:
        _kill_process_tree(proc)
        try:
            rem_out, rem_err = proc.communicate(timeout=2.0)
        except Exception:
            rem_out, rem_err = "", ""
        out = rem_out or (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        err = rem_err or (exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
        return -1, out, f"TIMEOUT after {timeout_s:.0f}s: {err}"
    except Exception as exc:
        _kill_process_tree(proc)
        return -1, "", str(exc)


def run_slither_analysis(
    repo_dir: str | Path,
    *,
    scope_files: Sequence[Path] | None = None,
    timeout_s: float = 65.0,
) -> dict[str, Any]:
    """Execute Slither static/CFG analysis on a Solidity repo and return filtered detectors."""
    tools = get_defi_toolchain_status()
    slither_bin = tools["slither"]
    if not slither_bin or not tools["solc"]:
        return {"ran": False, "reason": "slither_or_solc_missing", "findings": []}

    root_in = Path(repo_dir).resolve()
    if not root_in.is_dir():
        return {"ran": False, "reason": "not_a_directory", "findings": []}
    root = _resolve_foundry_root(root_in) or root_in

    env = _subprocess_env(root)
    cmd = [
        slither_bin,
        ".",
        "--json",
        "-",
    ]
    rc, stdout, stderr = _run_subprocess(cmd, cwd=root, timeout_s=timeout_s, env=env)

    parsed: dict[str, Any] = {}
    if stdout.strip():
        m = re.search(r"\{.*\}", stdout, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except json.JSONDecodeError:
                parsed = {}

    if not parsed or not isinstance(parsed.get("results"), dict):
        return {
            "ran": True,
            "ok": False,
            "returncode": rc,
            "error": (stderr or stdout or "slither compile error")[:400],
            "findings": [],
        }

    scope_set = {p.resolve() for p in (scope_files or ())}
    raw_detectors = parsed["results"].get("detectors") or []
    findings: list[dict[str, Any]] = []
    for det in raw_detectors:
        if not isinstance(det, dict):
            continue
        check_id = str(det.get("check") or "").strip()
        impact = str(det.get("impact") or "Low").strip().capitalize()
        conf = str(det.get("confidence") or "Medium").strip().capitalize()
        if check_id in _NOISE_SLITHER_DETECTORS or impact not in ("High", "Medium"):
            continue

        file_path = ""
        line = 1
        contract_name = "TargetContract"
        fn_name = "unknown"
        for el in det.get("elements") or []:
            if not isinstance(el, dict):
                continue
            sm = el.get("source_mapping") or {}
            rel_f = str(sm.get("filename_relative") or sm.get("filename_short") or "").strip()
            if rel_f and not file_path:
                file_path = rel_f
                lines_arr = sm.get("lines") or []
                if lines_arr:
                    line = int(lines_arr[0])
            cur_el: dict[str, Any] | None = el
            while isinstance(cur_el, dict):
                etype = str(cur_el.get("type") or "")
                ename = str(cur_el.get("name") or "")
                if etype == "function" and fn_name == "unknown" and ename:
                    fn_name = ename
                elif etype == "contract" and contract_name == "TargetContract" and ename:
                    contract_name = ename
                cur_ts = cur_el.get("type_specific_fields") or {}
                cur_el = cur_ts.get("parent") if isinstance(cur_ts, dict) else None

        if file_path:
            abs_rel = (root / file_path).resolve()
            low_f_parts = {p.lower() for p in Path(file_path).parts}
            if low_f_parts & _DEFAULT_SKIP_PARTS:
                continue
            if scope_set and abs_rel not in scope_set:
                continue
            file_path = str(abs_rel)

        findings.append(
            {
                "detector": check_id,
                "severity": impact,
                "confidence": conf,
                "file_path": file_path or str(root),
                "line": line,
                "contract_name": contract_name,
                "function_name": fn_name,
                "description": " ".join(str(det.get("description") or "").split())[:500],
            }
        )

    sev_rank = {"High": 0, "Medium": 1, "Low": 2}
    findings.sort(key=lambda x: (sev_rank.get(x["severity"], 9), x["file_path"], x["line"]))
    return {
        "ran": True,
        "ok": True,
        "returncode": rc,
        "raw_count": len(raw_detectors),
        "findings": findings,
    }


def _has_concrete_contract(src: str) -> bool:
    """Return True when Solidity source declares at least one concrete (non-abstract) `contract`."""
    clean = re.sub(r"//[^\n]*", "", src or "")
    clean = re.sub(r"/\*.*?\*/", "", clean, flags=re.DOTALL)
    clean = re.sub(r"\s+", " ", clean)
    return bool(re.search(r"(?<!\babstract\s)\bcontract\s+[A-Za-z_][A-Za-z0-9_]*\b", clean))


def validate_poc_no_cheats(sol_code: str, *, target_contract: str = "") -> tuple[bool, str]:
    """Reject non-exploit PoCs that forge state with `vm.store`, impersonate roles, or subclass dummy mutators."""
    src = sol_code or ""
    code_only = re.sub(r"//[^\n]*", "", src)
    code_only = re.sub(r"/\*.*?\*/", "", code_only, flags=re.DOTALL)
    if "pragma solidity" not in code_only or "contract " not in code_only:
        return False, "Missing Solidity pragma or Test contract"
    if not re.search(r"\bfunction\s+test", code_only):
        return False, "Missing `test*()` Foundry entrypoint"
    if "vm.store(" in code_only:
        return False, "Cheating `vm.store` storage override rejected"
    if _ADMIN_PRANK_RE.search(code_only):
        return False, "Privileged admin `vm.prank(owner/admin/gov)` rejected as non-exploit"
    if target_contract and re.search(
        rf"\bcontract\s+[A-Za-z_][A-Za-z0-9_]*\s+is\s+[^{{]*\b{re.escape(target_contract)}\b[^{{]*\{{[^}}]*\bfunction\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*(?:external|public)",
        code_only,
        flags=re.DOTALL,
    ):
        return False, f"Synthetic subclass mutator harness on `{target_contract}` is not a real exploit"
    if not re.search(r"\bassert(?:Eq|Gt|Ge|Lt|Le|True|False)?\s*\(", code_only):
        return False, "Missing Foundry `assert*` profit or invariant check"
    if target_contract and not re.search(rf"\b{re.escape(target_contract)}\b", code_only):
        return False, f"PoC does not reference target contract `{target_contract}`"
    if "new " not in code_only and "target" not in code_only.lower() and (not target_contract or target_contract not in code_only):
        return False, "PoC does not instantiate or invoke target contract"
    return True, "ok"


def _strip_code_fences(text: str) -> str:
    txt = (text or "").strip()
    m = re.search(r"```(?:solidity|sol)?\s*(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return txt


def _extract_json_or_code(raw: str) -> dict[str, Any]:
    txt = (raw or "").strip()
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    sol = _strip_code_fences(txt)
    if "pragma solidity" in sol and "contract " in sol:
        return {"exploitable": True, "poc_solidity": sol}
    return {}


def _list_ollama_models(base_url: str, timeout_s: float = 4.0) -> list[str]:
    tags_url = re.sub(r"/v1/?$", "", base_url.rstrip("/")) + "/api/tags"
    try:
        req = urllib.request.Request(tags_url, headers={"User-Agent": "math-whiz/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            data = json.loads(r.read().decode("utf-8"))
        return [str(m.get("name") or "") for m in (data.get("models") or []) if m.get("name")]
    except Exception:
        return []


def _call_audit_llm(
    system: str,
    prompt: str,
    *,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    timeout_s: float = 180.0,
) -> tuple[str, str, str]:
    """Call strongest available coding LLM (remote Prover -> local Ollama coder model fallback).

    Returns `(content, model_used, note)`.
    """
    candidates: list[tuple[str, str, str]] = []
    if llm_base_url and llm_model:
        candidates.append((llm_base_url.rstrip("/"), llm_model, os.environ.get("MATH_WHIZ_PROVER_KEY", "").strip()))
    else:
        audit_url = os.environ.get("MATH_WHIZ_AUDIT_URL", "").strip().rstrip("/")
        audit_mod = os.environ.get("MATH_WHIZ_AUDIT_MODEL", "").strip()
        audit_key = (
            os.environ.get("MATH_WHIZ_AUDIT_KEY")
            or os.environ.get("MATH_WHIZ_PROVER_KEY")
            or os.environ.get("RUNPOD_API_KEY")
            or ""
        ).strip()
        if audit_url and audit_mod:
            candidates.append((audit_url, audit_mod, audit_key))

        p_url = os.environ.get("MATH_WHIZ_PROVER_URL", "").strip().rstrip("/")
        p_mod = os.environ.get("MATH_WHIZ_PROVER_MODEL", "").strip()
        p_key = (
            os.environ.get("MATH_WHIZ_PROVER_KEY")
            or os.environ.get("RUNPOD_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or ""
        ).strip()
        if p_url and p_mod and ("api.runpod.ai" not in p_url or p_key):
            candidates.append((p_url, p_mod, p_key))

        cb_url = os.environ.get("MATH_WHIZ_CODEBOT_URL", "").strip().rstrip("/")
        cb_mod = os.environ.get("MATH_WHIZ_CODEBOT_MODEL", "").strip()
        if cb_url and cb_mod and (cb_url, cb_mod, "") not in candidates:
            candidates.append((cb_url, cb_mod, ""))

        local_url = (os.environ.get("MATH_WHIZ_LLM_URL") or "http://127.0.0.1:11434/v1").strip().rstrip("/")
        avail = _list_ollama_models(local_url)
        pref_order = [
            *( [audit_mod] if audit_mod else [] ),
            "qwen2.5-coder:32b",
            "qwen2.5-coder:14b",
            "qwen2.5-coder:7b",
            "codebot-8b",
            "mathwhiz-distill:7b",
            "qwen3:8b-q4_K_M",
            "deepseek-r1:8b",
            os.environ.get("MATH_WHIZ_LLM_MODEL", "mathwhiz-distill:1.5b").strip(),
        ]
        chosen_local = ""
        for p in pref_order:
            if p and p in avail:
                chosen_local = p
                break
        if not chosen_local:
            chosen_local = audit_mod or os.environ.get("MATH_WHIZ_LLM_MODEL", "").strip()
        if local_url and chosen_local and (local_url, chosen_local, "") not in candidates:
            candidates.append((local_url, chosen_local, ""))

    errors: list[str] = []
    for base_url, mod, api_key in candidates:
        endpoint = base_url if base_url.endswith("/chat/completions") else (f"{base_url}/chat/completions" if base_url.endswith("/v1") else f"{base_url}/v1/chat/completions")
        is_local = any(h in endpoint for h in ("127.0.0.1", "localhost", ":11434"))
        is_pod_ollama = "-11434.proxy.runpod.net" in endpoint
        headers = {"Content-Type": "application/json", "User-Agent": "math-whiz/1.0"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        base_payload: dict[str, Any] = {
            "model": mod,
            "temperature": 0.1,
            "max_tokens": 2200 if is_local else 4096,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        }
        payload = dict(base_payload)
        used_extras = False
        if is_local:
            payload["format"] = "json"
            payload["options"] = {"num_ctx": 4096, "num_predict": 1000}
        elif is_pod_ollama:
            payload["response_format"] = {"type": "json_object"}
            used_extras = True
        else:
            payload["response_format"] = {"type": "json_object"}
            used_extras = True
            if "glm-5" in mod.lower() or "b1dd8hy2hqo1nb" in endpoint or "deepseek-r1" in mod.lower():
                effort = (os.environ.get("MATH_WHIZ_PROVER_REASONING_EFFORT") or "low").strip()
                if effort:
                    payload["reasoning_effort"] = effort

        for attempt in range(2):
            req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                msg = (raw.get("choices") or [{}])[0].get("message") or {}
                txt = str(msg.get("content") or msg.get("reasoning") or msg.get("reasoning_content") or "")
                txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
                if txt:
                    return txt, mod, "; ".join(errors) if errors else "ok"
                break
            except urllib.error.HTTPError as exc:
                if attempt == 0 and used_extras and exc.code in (400, 422):
                    payload = dict(base_payload)
                    used_extras = False
                    continue
                errors.append(f"{mod}: HTTP {exc.code}")
                break
            except Exception as exc:
                errors.append(f"{mod}: {str(exc)[:100]}")
                break

    return "", "", "; ".join(errors) or "no_llm_configured"


_CORE_FILE_TOKENS = (
    "vault",
    "bridge",
    "pool",
    "lend",
    "hook",
    "router",
    "swap",
    "stake",
    "manager",
    "core",
    "oracle",
    "deposit",
    "withdraw",
    "reserve",
    "mint",
    "token",
)


def _norm_path_key(p: str | Path) -> str:
    try:
        return str(Path(p).resolve()).lower()
    except Exception:
        return str(p).lower()


def _infer_contract_name(fpath: Path, src: str) -> str:
    m = re.search(r"\bcontract\s+([A-Za-z_][A-Za-z0-9_]*)\b", src or "")
    return m.group(1) if m else fpath.stem


def _rank_verification_targets(
    repo_dir: Path,
    static_findings: Sequence[Any],
    slither_findings: Sequence[dict[str, Any]],
    *,
    scope_files: Sequence[Path] = (),
    skip_files: Sequence[str] = (),
    max_targets: int = 3,
) -> list[dict[str, Any]]:
    """Aggregate Z3 and Slither leads (plus core contract fallbacks) and rank highest-probability bugs."""
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    skip_set = {_norm_path_key(s) for s in skip_files if str(s).strip()}
    concrete_cache: dict[str, bool] = {}

    def _is_concrete_target(fp_str: str) -> bool:
        key = _norm_path_key(fp_str)
        if key not in concrete_cache:
            p = Path(fp_str)
            if not p.is_file():
                cand = repo_dir / fp_str
                p = cand if cand.is_file() else p
            if not p.is_file():
                concrete_cache[key] = True
            else:
                try:
                    concrete_cache[key] = _has_concrete_contract(p.read_text(encoding="utf-8", errors="ignore"))
                except OSError:
                    concrete_cache[key] = False
        return concrete_cache[key]

    def _bucket(file_path: str, contract_name: str) -> dict[str, Any]:
        key = (file_path, contract_name)
        if key not in grouped:
            grouped[key] = {
                "file_path": file_path,
                "contract_name": contract_name,
                "score": 0,
                "leads": [],
                "matching_finding_indices": [],
            }
        return grouped[key]

    sev_score = {"High": 30, "Medium": 15, "Low": 4}
    for idx, fnd in enumerate(static_findings):
        if getattr(fnd, "access_gated", False):
            continue
        fp = str(getattr(fnd, "file_path", ""))
        if _norm_path_key(fp) in skip_set or not _is_concrete_target(fp):
            continue
        cn = str(getattr(fnd, "contract_name", "TargetContract"))
        b = _bucket(fp, cn)
        b["score"] += sev_score.get(str(getattr(fnd, "severity", "Low")), 4)
        b["matching_finding_indices"].append(idx)
        b["leads"].append(
            f"[Z3/{fnd.severity}] {fnd.function_name}(): {fnd.category} — {fnd.summary[:200]}"
        )

    for sf in slither_findings:
        fp = str(sf.get("file_path") or "")
        cn = str(sf.get("contract_name") or "TargetContract")
        try:
            abs_fp = str((repo_dir / fp).resolve()) if fp and not Path(fp).is_absolute() else fp
        except Exception:
            abs_fp = fp
        if _norm_path_key(abs_fp) in skip_set or not _is_concrete_target(abs_fp):
            continue
        b = _bucket(abs_fp, cn)
        b["score"] += sev_score.get(str(sf.get("severity") or "Low"), 4)
        b["leads"].append(
            f"[Slither/{sf.get('severity')}] {sf.get('detector')} in {sf.get('function_name')}(): {str(sf.get('description') or '')[:220]}"
        )

    seen_files = {_norm_path_key(v["file_path"]) for v in grouped.values()}
    limit = max(1, int(max_targets))
    if len(grouped) < limit and scope_files:
        candidates: list[tuple[int, str, str]] = []
        for sf_path in scope_files:
            nf = _norm_path_key(sf_path)
            if nf in skip_set or nf in seen_files or not Path(sf_path).is_file():
                continue
            low_name = sf_path.name.lower()
            if low_name.startswith("i") and len(sf_path.stem) > 1 and sf_path.stem[1:2].isupper():
                continue
            try:
                src = sf_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not _has_concrete_contract(src) or "function " not in src:
                continue
            c_name = _infer_contract_name(sf_path, src)
            token_hits = sum(3 for tok in _CORE_FILE_TOKENS if tok in low_name or tok in c_name.lower())
            val_ops = sum(src.count(k) for k in ("transfer", "mint", "burn", "swap", "withdraw", "deposit", "delegatecall", "external"))
            candidates.append((token_hits * 5 + min(15, val_ops), str(sf_path.resolve()), c_name))
        candidates.sort(key=lambda x: x[0], reverse=True)
        for score_val, fp_abs, c_name in candidates[: max(0, limit - len(grouped))]:
            b = _bucket(fp_abs, c_name)
            b["score"] = max(b["score"], 2 + min(10, score_val // 4))
            b["leads"].append(
                f"[DeepAudit] Core state-transition & value-flow contract `{c_name}` — audit accounting, rounding, access control, reentrancy, and cross-contract invariants."
            )

    ranked = sorted(grouped.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:limit]


def verify_repo_exploits_with_forge(
    repo_dir: str | Path,
    *,
    static_findings: Sequence[Any] = (),
    slither_findings: Sequence[dict[str, Any]] = (),
    scope_files: Sequence[Path] = (),
    skip_files: Sequence[str] = (),
    max_targets: int = 3,
    max_repairs: int = 2,
    poc_generator: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    forge_timeout_s: float = 45.0,
    require_build_for_llm: bool = True,
) -> dict[str, Any]:
    """Synthesize and execute real Foundry `forge test` PoCs against target contracts in `repo_dir`.

    Returns `{"ran": bool, "verified_exploits": [...], "attempts": [...], "build_ok": bool, ...}`.
    """
    tools = get_defi_toolchain_status()
    forge_bin = tools["forge"]
    root_in = Path(repo_dir).resolve()
    root = _resolve_foundry_root(root_in) or root_in
    is_foundry = (root / "foundry.toml").is_file()
    env = _subprocess_env(root)

    forge_build_ok = False
    build_reason = "forge_not_installed" if not forge_bin else ("not_a_foundry_repo" if not is_foundry else "forge_build_failed")
    build_error_tail = ""
    if forge_bin and is_foundry:
        build_timeout = max(45.0, float(forge_timeout_s) * 1.5)
        build_rc, build_out, build_err = _run_subprocess(
            [forge_bin, "build", "--skip", "*/test/*", "*/script/*"],
            cwd=root,
            timeout_s=build_timeout,
            env=env,
        )
        if build_rc != 0:
            err_lower = (build_err + "\n" + build_out).lower()
            if "unexpected argument" in err_lower or "unknown option" in err_lower or "unrecognized" in err_lower:
                build_rc, build_out, build_err = _run_subprocess(
                    [forge_bin, "build"],
                    cwd=root,
                    timeout_s=build_timeout,
                    env=env,
                )
        forge_build_ok = bool(build_rc == 0)
        build_reason = "ok" if forge_build_ok else "forge_build_failed"
        if not forge_build_ok:
            build_error_tail = (build_err or build_out)[-800:]

    if not forge_build_ok and require_build_for_llm and poc_generator is None:
        return {
            "ran": True,
            "build_ok": False,
            "reason": build_reason,
            "build_error": build_error_tail,
            "targets_attempted": 0,
            "attempted_files": [],
            "verified_exploits": [],
            "attempts": [],
            "teacher_traces": [],
        }

    targets = _rank_verification_targets(
        root,
        static_findings,
        slither_findings,
        scope_files=scope_files,
        skip_files=skip_files,
        max_targets=max_targets,
    )
    if not targets:
        return {
            "ran": True,
            "build_ok": forge_build_ok,
            "reason": "no_candidate_targets",
            "build_error": build_error_tail,
            "attempted_files": [],
            "verified_exploits": [],
            "attempts": [],
        }

    has_forge_std = (root / "lib" / "forge-std").is_dir()
    test_rel_dir = _read_foundry_test_dir(root)
    test_abs_dir = root / test_rel_dir
    if forge_build_ok:
        test_abs_dir.mkdir(parents=True, exist_ok=True)
    sol_ver = detect_repo_solc_version(root) or "^0.8.20"
    if not sol_ver.startswith("^") and sol_ver[:1].isdigit():
        pragma_ver = f"^{sol_ver}"
    else:
        pragma_ver = sol_ver

    remappings_txt = ""
    if (root / "remappings.txt").is_file():
        remappings_txt = (root / "remappings.txt").read_text(encoding="utf-8", errors="ignore")[:800]

    verified_exploits: list[dict[str, Any]] = []
    attempts_log: list[dict[str, Any]] = []
    teacher_traces: list[dict[str, Any]] = []
    attempted_files: list[str] = []

    for tgt in targets:
        fpath = Path(tgt["file_path"])
        if not fpath.is_file():
            cand = root / tgt["file_path"]
            if cand.is_file():
                fpath = cand
            else:
                continue
        attempted_files.append(_norm_path_key(fpath))

        try:
            rel_import = os.path.relpath(fpath, test_abs_dir).replace("\\", "/")
            if not rel_import.startswith("."):
                rel_import = f"./{rel_import}"
            contract_src = fpath.read_text(encoding="utf-8", errors="ignore")[:8500]
        except Exception:
            continue

        compact_audit_prompt = (
            f"Audit contract `{tgt['contract_name']}` ({fpath.name}) for exploitability and emit strict JSON with runnable Foundry PoC or guarded dismissal.\n"
            + "Leads:\n- "
            + "\n- ".join(tgt["leads"][:5])
            + f"\n\nSource:\n```solidity\n{contract_src[:2800]}\n```"
        )
        prior_error = ""
        prior_poc = ""
        rejected_attempts: list[dict[str, str]] = []
        rounds_cap = (1 + max(0, int(max_repairs))) if forge_build_ok else 1
        for round_idx in range(rounds_cap):
            ctx = {
                "repo_dir": str(root),
                "contract_name": tgt["contract_name"],
                "file_path": str(fpath),
                "relative_import_from_test": rel_import,
                "has_forge_std": has_forge_std,
                "pragma": pragma_ver,
                "remappings": remappings_txt,
                "leads": tgt["leads"][:6],
                "contract_source": contract_src,
                "prior_poc": prior_poc,
                "prior_error": prior_error,
                "round": round_idx + 1,
            }
            if poc_generator is not None:
                resp_obj = poc_generator(ctx)
                model_used = "custom_generator"
            else:
                test_import_hint = (
                    'import "forge-std/Test.sol";'
                    if has_forge_std
                    else "CRITICAL: lib/forge-std is NOT installed — NEVER import \"forge-std/Test.sol\" or `is Test`! Write a standalone test contract declaring `interface Vm { function deal(address,uint256) external; function prank(address) external; }` + `Vm constant vm = Vm(address(uint160(uint256(keccak256(\"hevm cheat code\")))));` and include `function assertTrue(bool ok) internal pure { require(ok); }` / `function assertEq(uint256 a, uint256 b) internal pure { require(a == b); }` helpers."
                )
                sys_prompt = (
                    "You are an elite EVM security researcher writing runnable Foundry exploit PoCs. "
                    "Never use `vm.store`, never impersonate `owner`/`admin`/`gov` to exploit privileged functions, "
                    "never invent synthetic vulnerable subclasses (`contract Exploit is Target { function setValue... }`) "
                    "or flag self-multicalls (`address(this).delegatecall`) or unconditional-revert read helpers as exploits, "
                    "and return strict JSON only."
                )
                user_prompt = (
                    f"Write a COMPLETE Foundry Solidity test demonstrating a real unprivileged exploit against `{tgt['contract_name']}`.\n"
                    f"Test file location: `{test_rel_dir}/PoC.t.sol`, so import target contract using: `import \"{rel_import}\";`\n"
                    f"Pragma target: `{pragma_ver}`\n"
                    f"Foundry test support: {test_import_hint}\n"
                    + (f"Repo remappings:\n{remappings_txt}\n" if remappings_txt else "")
                    + "Ranked static/Z3/Slither leads:\n- "
                    + "\n- ".join(tgt["leads"][:5])
                    + f"\n\nTarget contract source:\n```solidity\n{contract_src}\n```\n"
                    + (
                        f"\nPrevious attempt failed to verify:\nError output:\n{prior_error[-1200:]}\nPrevious code:\n```solidity\n{prior_poc[:3500]}\n```\n"
                        if prior_error
                        else ""
                    )
                    + 'Return JSON ONLY: {"exploitable": true/false, "title": "...", "severity": "High|Medium", "summary": "...", "poc_solidity": "complete Solidity file starting with // SPDX-License-Identifier: MIT"}'
                )
                raw_txt, model_used, llm_note = _call_audit_llm(
                    sys_prompt,
                    user_prompt,
                    llm_base_url=llm_base_url,
                    llm_model=llm_model,
                )
                resp_obj = _extract_json_or_code(raw_txt)
                if not resp_obj:
                    attempts_log.append(
                        {
                            "contract": tgt["contract_name"],
                            "round": round_idx + 1,
                            "status": "llm_no_response",
                            "model": model_used,
                            "detail": llm_note,
                        }
                    )
                    break

            if resp_obj.get("exploitable") is False:
                reason_txt = str(resp_obj.get("summary") or resp_obj.get("reason") or "guarded")
                attempts_log.append(
                    {
                        "contract": tgt["contract_name"],
                        "round": round_idx + 1,
                        "status": "dismissed_not_exploitable",
                        "model": model_used,
                        "detail": reason_txt,
                    }
                )
                teacher_traces.append(
                    {
                        "kind": "safe_triage",
                        "contract_name": tgt["contract_name"],
                        "file_path": str(fpath),
                        "model": model_used,
                        "prompt": compact_audit_prompt,
                        "response_json": json.dumps(
                            {"exploitable": False, "title": str(resp_obj.get("title") or ""), "summary": reason_txt},
                            ensure_ascii=False,
                        ),
                    }
                )
                break

            poc_code = _strip_code_fences(str(resp_obj.get("poc_solidity") or ""))
            ok_cheat, cheat_reason = validate_poc_no_cheats(poc_code, target_contract=tgt["contract_name"])
            if not ok_cheat:
                prior_poc = poc_code
                prior_error = f"PoC validation rejected: {cheat_reason}"
                if poc_code:
                    rejected_attempts.append(
                        {
                            "rejected": json.dumps({"exploitable": True, "poc_solidity": poc_code}, ensure_ascii=False),
                            "error_hint": prior_error,
                        }
                    )
                attempts_log.append(
                    {
                        "contract": tgt["contract_name"],
                        "round": round_idx + 1,
                        "status": "cheat_or_schema_rejected",
                        "detail": cheat_reason,
                    }
                )
                continue

            if not forge_build_ok:
                attempts_log.append(
                    {
                        "contract": tgt["contract_name"],
                        "round": round_idx + 1,
                        "status": "llm_audit_hypothesis",
                        "model": model_used,
                        "title": str(resp_obj.get("title") or ""),
                        "severity": str(resp_obj.get("severity") or "Medium"),
                        "detail": str(resp_obj.get("summary") or "")[:400],
                    }
                )
                break

            uid = uuid.uuid4().hex[:8]
            tmp_test = test_abs_dir / f"__mathwhiz_verify_{uid}.t.sol"
            rel_match = f"{test_rel_dir}/__mathwhiz_verify_{uid}.t.sol".replace("\\", "/")
            try:
                tmp_test.write_text(poc_code, encoding="utf-8")
                rc, f_out, f_err = _run_subprocess(
                    [forge_bin, "test", "--match-path", rel_match, "-vvv"],
                    cwd=root,
                    timeout_s=forge_timeout_s,
                    env=env,
                )
            finally:
                try:
                    tmp_test.unlink(missing_ok=True)
                except OSError:
                    pass

            combined_trace = (f_out + "\n" + f_err).strip()
            has_pass = bool(rc == 0 and "[PASS]" in f_out and "[FAIL" not in f_out)
            attempts_log.append(
                {
                    "contract": tgt["contract_name"],
                    "round": round_idx + 1,
                    "status": "forge_pass" if has_pass else "forge_fail",
                    "model": model_used,
                    "trace_tail": combined_trace[-600:],
                }
            )
            if has_pass:
                win_title = str(resp_obj.get("title") or f"Foundry-Verified Exploit in {tgt['contract_name']}")
                win_sev = str(resp_obj.get("severity") or "High").capitalize()
                win_summ = str(resp_obj.get("summary") or "Exploit PoC compiled and passed `forge test` against target repo.")
                verified_exploits.append(
                    {
                        "contract_name": tgt["contract_name"],
                        "file_path": str(fpath),
                        "matching_finding_indices": list(tgt["matching_finding_indices"]),
                        "title": win_title,
                        "severity": win_sev,
                        "summary": win_summ,
                        "poc_solidity": poc_code,
                        "forge_trace": combined_trace[-2000:],
                        "model": model_used,
                        "rounds_used": round_idx + 1,
                    }
                )
                teacher_traces.append(
                    {
                        "kind": "forge_pass",
                        "contract_name": tgt["contract_name"],
                        "file_path": str(fpath),
                        "model": model_used,
                        "prompt": compact_audit_prompt,
                        "response_json": json.dumps(
                            {
                                "exploitable": True,
                                "poc_verified": True,
                                "severity": win_sev,
                                "title": win_title,
                                "summary": win_summ,
                                "poc_solidity": poc_code,
                            },
                            ensure_ascii=False,
                        ),
                        "rejected_attempts": rejected_attempts[:2],
                        "forge_trace": combined_trace[-600:],
                    }
                )
                break

            prior_poc = poc_code
            prior_error = combined_trace[-1600:]
            rejected_attempts.append(
                {
                    "rejected": json.dumps({"exploitable": True, "poc_solidity": poc_code}, ensure_ascii=False),
                    "error_hint": prior_error[:400],
                }
            )

    return {
        "ran": True,
        "build_ok": forge_build_ok,
        "reason": build_reason,
        "build_error": build_error_tail,
        "targets_attempted": len(targets),
        "attempted_files": attempted_files,
        "verified_exploits": verified_exploits,
        "attempts": attempts_log,
        "teacher_traces": teacher_traces,
    }
