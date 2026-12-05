"""Data acquisition from vietlott-data (GitHub) with optional Vietlott official cross-check."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup

from src.config import load_config, resolve_path


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_github_jsonl(
    url: str | None = None,
    dest_path: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Download raw Mega 6/45 JSONL dataset from vietvudanh/vietlott-data."""
    cfg = load_config()
    target_url = url or cfg["data"]["primary_url"]
    output_path = resolve_path(dest_path or cfg["data"]["raw_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    headers = {
        "User-Agent": "vietlott-645-ml-benchmark/1.0 (academic project IT3150)",
        "Accept": "text/plain, application/json, */*",
    }
    resp = requests.get(target_url, headers=headers, timeout=timeout)
    resp.raise_for_status()

    content = resp.text.replace("\r\n", "\n").strip() + "\n"
    output_path.write_text(content, encoding="utf-8")

    lines = [ln for ln in content.splitlines() if ln.strip()]
    return {
        "source": "github:vietvudanh/vietlott-data",
        "url": target_url,
        "dest_path": str(output_path),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "status_code": resp.status_code,
        "raw_line_count": len(lines),
        "file_size_bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
    }


def cross_check_vietlott_official(
    url: str | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Attempt a read-only cross-check against Vietlott's official Mega 6/45 page.

    Never bypasses anti-bot/CAPTCHA gates; reports status cleanly if inaccessible
    or dynamically rendered.
    """
    cfg = load_config()
    target_url = url or cfg["data"]["vietlott_official_url"]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
    }
    try:
        resp = requests.get(target_url, headers=headers, timeout=timeout)
        status = resp.status_code
        if status != 200:
            return {
                "checked": False,
                "url": target_url,
                "status_code": status,
                "note": f"Official site returned HTTP {status}; relying on primary GitHub dataset.",
                "latest_draws": [],
            }

        soup = BeautifulSoup(resp.text, "html.parser")
        text = soup.get_text(" ", strip=True)

        # Match draw id and its immediately associated draw date (e.g. "#01596 ngày 02/12/2026")
        header_match = re.search(r"#(\d{5})[^0-9]{0,30}(\d{2}/\d{2}/\d{4})", text)
        balls = [
            int(span.get_text(strip=True))
            for span in soup.select("span.bong_tron, .day_so_ket_qua_v2 span")
            if span.get_text(strip=True).isdigit()
        ]
        valid_balls = sorted([b for b in balls if 1 <= b <= 45][:6])

        parsed: list[dict[str, Any]] = []
        if header_match and len(valid_balls) == 6 and len(set(valid_balls)) == 6:
            dt = datetime.strptime(header_match.group(2), "%d/%m/%Y").strftime("%Y-%m-%d")
            parsed.append(
                {
                    "id": header_match.group(1),
                    "date": dt,
                    "result": valid_balls,
                }
            )

        return {
            "checked": True,
            "url": target_url,
            "status_code": status,
            "parsed_count": len(parsed),
            "latest_draws": parsed,
            "note": (
                "Parsed latest draw from Vietlott official page."
                if parsed
                else "Page fetched (HTTP 200) but HTML structure did not expose static ball table."
            ),
        }
    except Exception as exc:
        return {
            "checked": False,
            "url": target_url,
            "status_code": None,
            "note": f"Cross-check skipped due to network/access error: {type(exc).__name__}: {exc}",
            "latest_draws": [],
        }


def load_raw_jsonl(raw_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read raw JSON Lines file into a list of dicts."""
    cfg = load_config()
    path = resolve_path(raw_path or cfg["data"]["raw_path"])
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                obj["_line_no"] = line_no
                records.append(obj)
            except json.JSONDecodeError as exc:
                records.append({"_line_no": line_no, "_parse_error": str(exc)})
    return records
