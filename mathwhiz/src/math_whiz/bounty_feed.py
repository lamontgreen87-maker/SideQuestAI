"""Live DeFi Bug-Bounty & Audit-Contest Feed Discovery + Auto-Sync for Math Whiz.

Queries live public feeds from Cantina (`cantina.xyz/api/v0/bounties` & `/competitions`)
and Sherlock (`audits.sherlock.xyz/api/contests`), filters for active smart-contract programs
with public GitHub repositories, and populates `data/bounty_repos/` automatically along with
`.bounty_meta.json` reward/submission metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from math_whiz.bounty_repos import _slug_from_url, clone_bounty_repo, list_watched_bounty_repos
from math_whiz.memory import ExperienceStore
from math_whiz.notifier import get_alert_config

_GH_REPO_RE = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
_SKIP_ORGS_OR_REPOS = frozenset(
    {
        "d-xo/weird-erc20",
        "openzeppelin/openzeppelin-contracts",
        "foundry-rs/foundry",
        "transmissions11/solmate",
        "vectorized/solady",
    }
)
_NON_SC_TOKENS = (
    "weird-erc20",
    "audit-report",
    "audits",
    "public-docs",
    "-docs",
    "/docs",
    "interface",
    "-ui",
    "frontend",
    "website",
    "sdk",
    "-cli",
    "monad",
    "aztec-packages",
    "injective-core",
    "v4-chain",
    "mezod",
    "rundler",
    "erigon",
    "reth",
    "go-ethereum",
    "nethermind",
    "lighthouse",
    "prysm",
    "teku",
    "nimbus",
    "lodestar",
    "besu",
    "grandine",
)
_PREFER_SC_TOKENS = ("contract", "core", "protocol", "vault", "bounty", "periphery", "pool", "lending", "router", "bold", "musd", "exa")


_GENERIC_REPO_NAMES = frozenset({"protocol", "contracts", "core", "periphery", "sc", "bold", "musd", "exa", "grunt"})


def _bounty_repo_slug(repo_url: str) -> str:
    parts = (repo_url or "").replace("\\", "/").rstrip("/").split("/")
    base = _slug_from_url(repo_url)
    if len(parts) >= 2 and (base.lower() in _GENERIC_REPO_NAMES or len(base) <= 6):
        org = re.sub(r"[^A-Za-z0-9._-]+", "-", parts[-2]).strip(".-")
        if org:
            return f"{org}-{base}"
    return base


def _http_get_json(url: str, *, timeout_s: float = 12.0) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "math-whiz/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _clean_github_urls(raw_text: str) -> list[str]:
    """Extract likely Solidity smart-contract GitHub repository URLs from text/JSON."""
    found: list[str] = []
    seen: set[str] = set()
    for m in _GH_REPO_RE.finditer(raw_text or ""):
        org = m.group(1).strip(".")
        repo = m.group(2).strip(".")
        if repo.endswith(".git"):
            repo = repo[:-4]
        slug = f"{org}/{repo}"
        low = slug.lower()
        if not org or not repo or low in _SKIP_ORGS_OR_REPOS:
            continue
        if any(tok in low for tok in _NON_SC_TOKENS):
            continue
        url = f"https://github.com/{slug}"
        if url not in seen:
            seen.add(url)
            found.append(url)
    found.sort(key=lambda u: (0 if any(tok in u.lower() for tok in _PREFER_SC_TOKENS) else 1, len(u)))
    return found


def _parse_pot_usd(val: Any) -> float:
    try:
        return float(re.sub(r"[^0-9.]", "", str(val or "0")) or 0.0)
    except ValueError:
        return 0.0


def fetch_live_bounty_catalog(
    *,
    include_contests: bool = True,
    include_bounties: bool = True,
    max_items: int = 80,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """Fetch live active smart-contract contests and ongoing bug bounties from Cantina & Sherlock."""
    programs: list[dict[str, Any]] = []
    errors: list[str] = []
    seen_repos: set[str] = set()

    def _add_program(item: dict[str, Any]) -> None:
        repos = item.get("github_repos") or []
        if not repos:
            return
        primary = repos[0]
        if primary in seen_repos:
            return
        seen_repos.add(primary)
        programs.append(item)

    if include_bounties:
        try:
            cb_raw = _http_get_json("https://cantina.xyz/api/v0/bounties?limit=150", timeout_s=timeout_s)
            for b in cb_raw if isinstance(cb_raw, list) else []:
                if str(b.get("status") or "").lower() != "live":
                    continue
                gh_urls = _clean_github_urls(json.dumps(b))
                if not gh_urls:
                    continue
                pot_usd = _parse_pot_usd(b.get("totalRewardPot"))
                _add_program(
                    {
                        "platform": "Cantina",
                        "kind": "live_bounty",
                        "name": str(b.get("name") or gh_urls[0].split("/")[-1]),
                        "status": "live",
                        "reward_pot_usd": pot_usd,
                        "currency": str(b.get("currencyCode") or "USDC"),
                        "submission_url": str(b.get("url") or "https://cantina.xyz/opportunities"),
                        "github_repos": gh_urls,
                        "primary_repo": gh_urls[0],
                    }
                )
        except Exception as exc:
            errors.append(f"cantina_bounties: {exc}")

    if include_contests:
        try:
            cc_raw = _http_get_json("https://cantina.xyz/api/v0/competitions?limit=150", timeout_s=timeout_s)
            for c in cc_raw if isinstance(cc_raw, list) else []:
                st = str(c.get("status") or "").lower()
                if st in ("complete", "completed", "ended", "judging", "escalations_ended", "archived"):
                    continue
                gh_urls = _clean_github_urls(json.dumps(c))
                if not gh_urls:
                    continue
                pot_usd = _parse_pot_usd(c.get("totalRewardPot"))
                _add_program(
                    {
                        "platform": "Cantina",
                        "kind": "live_contest",
                        "name": str(c.get("name") or gh_urls[0].split("/")[-1]),
                        "status": st or "live",
                        "reward_pot_usd": pot_usd,
                        "currency": str(c.get("currencyCode") or "USDC"),
                        "submission_url": str(c.get("url") or "https://cantina.xyz/competitions"),
                        "github_repos": gh_urls,
                        "primary_repo": gh_urls[0],
                    }
                )
        except Exception as exc:
            errors.append(f"cantina_contests: {exc}")

        try:
            now_s = time.time()
            for page in (1, 2, 3):
                sh = _http_get_json(f"https://audits.sherlock.xyz/api/contests?page={page}", timeout_s=timeout_s)
                items = sh.get("items") or [] if isinstance(sh, dict) else []
                if not items:
                    break
                for it in items:
                    st = str(it.get("status") or "").upper()
                    ends_at = float(it.get("ends_at") or 0)
                    is_open = st not in ("FINISHED", "SHERLOCK_JUDGING", "ESCALATING") or ends_at > now_s
                    if not is_open:
                        continue
                    gh_urls = _clean_github_urls(json.dumps(it))
                    if not gh_urls:
                        continue
                    _add_program(
                        {
                            "platform": "Sherlock",
                            "kind": "live_contest",
                            "name": str(it.get("title") or gh_urls[0].split("/")[-1]),
                            "status": st or "OPEN",
                            "reward_pot_usd": _parse_pot_usd(it.get("prize_pool")),
                            "currency": str(it.get("token") or "USDC"),
                            "submission_url": f"https://audits.sherlock.xyz/contests/{it.get('id')}",
                            "github_repos": gh_urls,
                            "primary_repo": gh_urls[0],
                        }
                    )
        except Exception as exc:
            errors.append(f"sherlock_contests: {exc}")

        # Also check recent public contest repos on Code4rena & Sherlock GitHub orgs (first-hour launch watcher)
        _skip_org_suffixes = ("-judging", "-findings", "-mitigation", "-submissions", ".github", "readme")
        for org_plat, org_url, submit_base in (
            ("Code4rena", "https://api.github.com/orgs/code-423n4/repos?sort=created&direction=desc&per_page=15", "https://code4rena.com/audits"),
            ("Sherlock", "https://api.github.com/orgs/sherlock-audit/repos?sort=created&direction=desc&per_page=15", "https://audits.sherlock.xyz/contests"),
        ):
            try:
                gh_repos = _http_get_json(org_url, timeout_s=timeout_s)
                if not isinstance(gh_repos, list):
                    continue
                for grepo in gh_repos:
                    if not isinstance(grepo, dict) or grepo.get("archived"):
                        continue
                    r_name = str(grepo.get("name") or "")
                    low_n = r_name.lower()
                    if not r_name or any(low_n.endswith(sfx) or sfx in low_n for sfx in _skip_org_suffixes):
                        continue
                    html_u = str(grepo.get("html_url") or "")
                    if not html_u.startswith("https://github.com/"):
                        continue
                    _add_program(
                        {
                            "platform": org_plat,
                            "kind": "live_contest",
                            "name": r_name,
                            "status": "recent_repo",
                            "reward_pot_usd": 0.0,
                            "currency": "USDC",
                            "submission_url": submit_base,
                            "github_repos": [html_u],
                            "primary_repo": html_u,
                            "created_at": str(grepo.get("created_at") or ""),
                        }
                    )
            except Exception as exc:
                errors.append(f"{org_plat.lower()}_github: {exc}")

    # Rank live timed contests first, then sweet-spot ($25k-$500k) smart-contract bounties before giant mega-protocols
    def _rank_key(p: dict[str, Any]) -> tuple[int, int, float]:
        is_contest = 0 if p["kind"] == "live_contest" else 1
        pot = float(p.get("reward_pot_usd") or 0.0)
        sweet_spot = 0 if 25_000.0 <= pot <= 500_000.0 else (1 if pot > 500_000.0 else (1 if pot == 0.0 and p.get("status") == "recent_repo" else 2))
        return (is_contest, sweet_spot, -pot)

    programs.sort(key=_rank_key)
    return {
        "ok": bool(programs) or not errors,
        "count": len(programs[:max_items]),
        "programs": programs[:max_items],
        "errors": errors,
    }


def read_repo_bounty_meta(repo_dir: str | Path) -> dict[str, Any]:
    meta_path = Path(repo_dir) / ".bounty_meta.json"
    if not meta_path.is_file():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def auto_fill_bounty_repos(
    store: ExperienceStore | None = None,
    *,
    watch_dir: str | Path | None = None,
    max_repos: int = 3,
    min_reward_usd: float = 10_000.0,
    max_reward_usd: float = 1_500_000.0,
    verify_build: bool = False,
    catalog: dict[str, Any] | None = None,
    clone_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Automatically fetch live active contest/bounty repos into `data/bounty_repos/`."""
    if watch_dir is None and store is not None:
        watch_dir = get_alert_config(store).get("bounty_watch_dir") or "data/bounty_repos"
    target_root = Path(watch_dir or "data/bounty_repos")
    target_root.mkdir(parents=True, exist_ok=True)

    cat = catalog if catalog is not None else fetch_live_bounty_catalog()
    programs = list(cat.get("programs") or [])
    existing_names = {r["name"].lower() for r in list_watched_bounty_repos(target_root)}

    # Prefer bounded range first, then allow higher pots if needed to fill `max_repos`
    in_range = [
        p for p in programs
        if min_reward_usd <= float(p.get("reward_pot_usd") or 0.0) <= max_reward_usd
    ]
    outside_range = [p for p in programs if p not in in_range]
    ordered = [*in_range, *outside_range]

    cloner = clone_fn or clone_bounty_repo
    cloned_results: list[dict[str, Any]] = []
    skipped_existing = 0
    clone_errors: list[str] = []

    for prog in ordered:
        if len(cloned_results) >= max(1, int(max_repos)):
            break
        repo_url = str(prog.get("primary_repo") or "").strip()
        if not repo_url:
            continue
        slug = _bounty_repo_slug(repo_url)
        if slug.lower() in existing_names or (target_root / slug).exists():
            skipped_existing += 1
            continue
        try:
            res = cloner(
                repo_url,
                watch_dir=target_root,
                name=slug,
                verify_build=verify_build,
                init_submodules=True,
                timeout_s=120.0,
            )
            if int(res.get("in_scope_files") or 0) == 0:
                first_dest = Path(res["path"])
                # Try secondary repo URL if primary had 0 Solidity files
                for alt in (prog.get("github_repos") or [])[1:2]:
                    alt_slug = _bounty_repo_slug(alt)
                    res2 = cloner(
                        alt,
                        watch_dir=target_root,
                        name=alt_slug,
                        verify_build=verify_build,
                        init_submodules=True,
                        timeout_s=120.0,
                    )
                    if int(res2.get("in_scope_files") or 0) > 0:
                        if first_dest.is_dir():
                            shutil.rmtree(first_dest, ignore_errors=True)
                        res = res2
                        repo_url = alt
                        slug = alt_slug
                        break
                if int(res.get("in_scope_files") or 0) == 0:
                    if first_dest.is_dir():
                        shutil.rmtree(first_dest, ignore_errors=True)
                    clone_errors.append(f"{slug}: no Solidity files found")
                    continue
            dest = Path(res["path"])
            meta = {
                "platform": prog.get("platform"),
                "kind": prog.get("kind"),
                "program_name": prog.get("name"),
                "reward_pot_usd": prog.get("reward_pot_usd"),
                "currency": prog.get("currency"),
                "submission_url": prog.get("submission_url"),
                "repo_url": repo_url,
                "synced_at": int(time.time()),
            }
            (dest / ".bounty_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            cloned_results.append({**res, "bounty_meta": meta})
            existing_names.add(slug.lower())
        except Exception as exc:
            clone_errors.append(f"{slug}: {str(exc)[:180]}")

    return {
        "ok": True,
        "watch_dir": str(target_root),
        "catalog_count": len(programs),
        "cloned_count": len(cloned_results),
        "skipped_existing": skipped_existing,
        "cloned": cloned_results,
        "errors": [*list(cat.get("errors") or []), *clone_errors],
    }
