"""Thu thập dữ liệu gốc Mega 6/45 từ GitHub (vietlott-data) và đối soát chỉ đọc với vietlott.vn."""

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


def _extract_balls_from_vietlott_html(soup: BeautifulSoup) -> list[int]:
    """Trích xuất danh sách 6 số hợp lệ (từ 1 đến 45) từ HTML trang kết quả Vietlott."""
    extracted_balls: list[int] = []
    ball_elements = soup.select("span.bong_tron, .day_so_ket_qua_v2 span")

    for element in ball_elements:
        ball_text = element.get_text(strip=True)
        if ball_text.isdigit():
            ball_number = int(ball_text)
            if 1 <= ball_number <= 45:
                extracted_balls.append(ball_number)
                if len(extracted_balls) == 6:
                    break

    return sorted(extracted_balls)


def cross_check_vietlott_official(
    url: str | None = None,
    timeout: int = 15,
) -> dict[str, Any]:
    """Đối soát chỉ đọc kỳ quay mới nhất trên trang chính thức vietlott.vn.

    Hàm không bao giờ vượt rào CAPTCHA hay chống bot; nếu không truy cập được
    thì trả về trạng thái rõ ràng để dùng bộ dữ liệu chính từ GitHub.
    """
    config = load_config()
    target_url = url if url is not None else config["data"]["vietlott_official_url"]
    request_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
    }

    try:
        response = requests.get(target_url, headers=request_headers, timeout=timeout)
        status_code = response.status_code
        if status_code != 200:
            return {
                "checked": False,
                "url": target_url,
                "status_code": status_code,
                "note": f"Official site returned HTTP {status_code}; relying on primary GitHub dataset.",
                "latest_draws": [],
            }

        soup = BeautifulSoup(response.text, "html.parser")
        page_text = soup.get_text(" ", strip=True)

        # Tìm mã kỳ quay (5 chữ số sau dấu #) và ngày quay đi kèm (ví dụ: "#01596 ngày 02/12/2026")
        header_match = re.search(r"#(\d{5})[^0-9]{0,30}(\d{2}/\d{2}/\d{4})", page_text)
        valid_balls = _extract_balls_from_vietlott_html(soup)

        parsed_draws: list[dict[str, Any]] = []
        has_six_distinct_balls = len(valid_balls) == 6 and len(set(valid_balls)) == 6
        if header_match is not None and has_six_distinct_balls:
            raw_draw_date = header_match.group(2)
            draw_date_iso = datetime.strptime(raw_draw_date, "%d/%m/%Y").strftime("%Y-%m-%d")
            parsed_draws.append(
                {
                    "id": header_match.group(1),
                    "date": draw_date_iso,
                    "result": valid_balls,
                }
            )

        if parsed_draws:
            note_message = "Parsed latest draw from Vietlott official page."
        else:
            note_message = (
                "Page fetched (HTTP 200) but HTML structure did not expose static ball table."
            )

        return {
            "checked": True,
            "url": target_url,
            "status_code": status_code,
            "parsed_count": len(parsed_draws),
            "latest_draws": parsed_draws,
            "note": note_message,
        }
    except Exception as error:
        return {
            "checked": False,
            "url": target_url,
            "status_code": None,
            "note": f"Cross-check skipped due to network/access error: {type(error).__name__}: {error}",
            "latest_draws": [],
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
