"""Thu thập dữ liệu gốc Mega 6/45 từ GitHub (vietlott-data)"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.config import load_config, resolve_path


def sha256_file(file_path: Path) -> str:
    """Tính mã băm SHA-256 của một tệp tin để kiểm tra tính toàn vẹn dữ liệu."""
    file_hash = hashlib.sha256()
    chunk_size_bytes = 65536

    with file_path.open("rb") as binary_file:
        while True:
            chunk = binary_file.read(chunk_size_bytes)
            if not chunk:
                break
            file_hash.update(chunk)

    return file_hash.hexdigest()


def fetch_github_jsonl(
    url: str | None = None,
    dest_path: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    """Tải tệp JSONL lịch sử Mega 6/45 từ kho dữ liệu mở vietvudanh/vietlott-data."""
    config = load_config()
    target_url = url if url is not None else config["data"]["primary_url"]
    raw_destination = dest_path if dest_path is not None else config["data"]["raw_path"]
    output_path = resolve_path(raw_destination)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    request_headers = {
        "User-Agent": "vietlott-645-ml-benchmark/1.0 (academic project IT3150)",
        "Accept": "text/plain, application/json, */*",
    }
    response = requests.get(target_url, headers=request_headers, timeout=timeout)
    response.raise_for_status()

    # Chuẩn hóa ký tự xuống dòng về '\n' để nhất quán giữa Windows và Linux
    normalized_content = response.text.replace("\r\n", "\n").strip() + "\n"
    output_path.write_text(normalized_content, encoding="utf-8")

    non_empty_lines: list[str] = []
    for line_text in normalized_content.splitlines():
        if line_text.strip():
            non_empty_lines.append(line_text)

    return {
        "source": "github:vietvudanh/vietlott-data",
        "url": target_url,
        "dest_path": str(output_path),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "status_code": response.status_code,
        "raw_line_count": len(non_empty_lines),
        "file_size_bytes": output_path.stat().st_size,
        "sha256": sha256_file(output_path),
    }


def load_raw_jsonl(raw_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Đọc từng dòng tệp JSON Lines thô thành danh sách dictionary."""
    config = load_config()
    selected_path = raw_path if raw_path is not None else config["data"]["raw_path"]
    file_path = resolve_path(selected_path)

    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as input_file:
        for line_number, line_text in enumerate(input_file, start=1):
            stripped_line = line_text.strip()
            if not stripped_line:
                continue
            try:
                record = json.loads(stripped_line)
                record["_line_no"] = line_number
                records.append(record)
            except json.JSONDecodeError as error:
                records.append({"_line_no": line_number, "_parse_error": str(error)})

    return records
