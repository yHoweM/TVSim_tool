#!/usr/bin/env python3
import argparse
import html
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import socket
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

CORE_VENUES = {"DAC", "ISSCC", "ISCA", "JSSC"}


def normalize_text(value: str) -> str:
    value = html.unescape(value).lower().replace("–", "-").replace("—", "-")
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def normalize_doi(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value)
    return value.rstrip(" .")


def venue_labels(source_name: str, venues: dict[str, list[str]]) -> list[str]:
    normalized = normalize_text(source_name)
    matches = []
    for label, aliases in venues.items():
        for alias in aliases:
            pattern = rf"(?<![a-z0-9]){re.escape(normalize_text(alias))}(?![a-z0-9])"
            if re.search(pattern, normalized):
                matches.append(label)
                break
    return matches


def request_json(base_url: str, params: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    url = base_url + "?" + urlencode(params)
    timeout = int(config["request_timeout_seconds"])
    retries = int(config["request_retries"])
    last_error: Exception | None = None
    for attempt in range(retries):
        request = Request(
            url,
            headers={
                "Accept": "application/json",
                "User-Agent": config["user_agent"],
            },
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            last_error = exc
            if exc.code not in {429, 500, 502, 503, 504}:
                break
        except (URLError, TimeoutError, socket.timeout, json.JSONDecodeError) as exc:
            last_error = exc
        if attempt + 1 < retries:
            time.sleep(2**attempt)
    source = base_url.split("/")[2]
    raise RuntimeError(f"{source} request failed: {last_error}")


def openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    if not inverted_index:
        return ""
    positions = []
    for word, indices in inverted_index.items():
        positions.extend((index, word) for index in indices)
    return " ".join(word for _, word in sorted(positions))


def source_names_openalex(item: dict[str, Any]) -> str:
    names = []
    locations = [item.get("primary_location"), *item.get("locations", [])]
    for location in locations:
        if not location:
            continue
        source = location.get("source") or {}
        name = source.get("display_name")
        if name and name not in names:
            names.append(name)
    return "; ".join(names)


def search_openalex(
    query: dict[str, Any],
    start_date: date,
    end_date: date,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    params = {
        "search": query["query"],
        "filter": f"from_publication_date:{start_date},to_publication_date:{end_date}",
        "per-page": min(200, int(config["results_per_query"])),
    }
    api_key = os.environ.get("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key
    payload = request_json("https://api.openalex.org/works", params, config)
    records = []
    for item in payload.get("results", []):
        title = item.get("title") or ""
        if not title:
            continue
        primary = item.get("primary_location") or {}
        doi = item.get("doi") or ""
        records.append(
            {
                "title": title,
                "doi": normalize_doi(doi),
                "date": item.get("publication_date") or "",
                "venue": source_names_openalex(item),
                "url": primary.get("landing_page_url") or doi or item.get("id") or "",
                "abstract": openalex_abstract(item.get("abstract_inverted_index")),
                "topics": {query["topic"]},
                "signals": set(query["signals"]),
                "required_signals": set(query.get("required_signals", query["signals"])),
                "sources": {"OpenAlex"},
            }
        )
    return records


def crossref_date(item: dict[str, Any]) -> str:
    for field in ("published-online", "published-print", "published", "issued", "created"):
        parts = item.get(field, {}).get("date-parts", [])
        if parts and parts[0]:
            values = list(parts[0]) + [1, 1]
            return f"{values[0]:04d}-{values[1]:02d}-{values[2]:02d}"
    return ""


def crossref_abstract(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", value)
    return " ".join(html.unescape(value).split())


def search_crossref(
    query: dict[str, Any],
    start_date: date,
    end_date: date,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    params = {
        "query.bibliographic": query["query"],
        "filter": f"from-pub-date:{start_date},until-pub-date:{end_date}",
        "rows": min(1000, int(config.get("crossref_results_per_query", 25))),
    }
    mailto = os.environ.get("CROSSREF_MAILTO")
    if mailto:
        params["mailto"] = mailto
    payload = request_json("https://api.crossref.org/works", params, config)
    records = []
    for item in payload.get("message", {}).get("items", []):
        titles = item.get("title") or []
        if not titles:
            continue
        container = item.get("container-title") or []
        event_name = item.get("event", {}).get("name", "")
        doi = item.get("DOI") or ""
        records.append(
            {
                "title": titles[0],
                "doi": normalize_doi(doi),
                "date": crossref_date(item),
                "venue": "; ".join([*container, event_name]).strip("; "),
                "url": item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
                "abstract": crossref_abstract(item.get("abstract", "")),
                "topics": {query["topic"]},
                "signals": set(query["signals"]),
                "required_signals": set(query.get("required_signals", query["signals"])),
                "sources": {"Crossref"},
            }
        )
    return records


SEARCHERS = {"openalex": search_openalex, "crossref": search_crossref}


def record_key(record: dict[str, Any]) -> str:
    if record["doi"]:
        return "doi:" + record["doi"]
    return "title:" + normalize_text(record["title"])


def merge_record(existing: dict[str, Any], incoming: dict[str, Any]) -> None:
    existing["topics"].update(incoming["topics"])
    existing["signals"].update(incoming["signals"])
    existing["sources"].update(incoming["sources"])
    existing["venue_labels"].update(incoming["venue_labels"])
    if not existing.get("abstract") and incoming.get("abstract"):
        existing["abstract"] = incoming["abstract"]
    if not existing.get("venue") and incoming.get("venue"):
        existing["venue"] = incoming["venue"]
    if not existing.get("url") and incoming.get("url"):
        existing["url"] = incoming["url"]


def prepare_record(record: dict[str, Any], venues: dict[str, list[str]]) -> dict[str, Any] | None:
    labels = venue_labels(record["venue"], venues)
    if not labels:
        return None
    title_text = normalize_text(record["title"])
    abstract_text = normalize_text(record["abstract"])
    combined = title_text + " " + abstract_text
    if not any(normalize_text(signal) in combined for signal in record["required_signals"]):
        return None
    record["venue_labels"] = set(labels)
    return record


def priority(record: dict[str, Any]) -> int:
    title_text = normalize_text(record["title"])
    abstract_text = normalize_text(record["abstract"])
    title_hits = sum(
        normalize_text(signal) in title_text for signal in record["signals"]
    )
    abstract_hits = sum(
        normalize_text(signal) in abstract_text for signal in record["signals"]
    )
    core_bonus = 5 if record["venue_labels"] & CORE_VENUES else 0
    return min(
        100,
        20 + 7 * len(record["topics"]) + 4 * title_hits + min(12, abstract_hits) + core_bonus,
    )


def render_digest(
    records: list[dict[str, Any]],
    start_date: date,
    end_date: date,
    selected_sources: list[str],
    warnings: list[str],
) -> str:
    lines = [
        f"# 硬件加速器候选文献 | {end_date.isoformat()}",
        "",
        f"检索窗口：{start_date.isoformat()} 至 {end_date.isoformat()}（含首尾日期）。",
        f"检索来源：{', '.join(selected_sources)}。",
        "",
        "> 本清单仅基于公开元数据和可用摘要自动检索。检索优先级不是论文质量评分；候选需要进一步进行摘要或全文精读。",
        "",
        f"共保留 {len(records)} 篇目标 venue 候选。",
        "",
    ]
    if not records:
        lines.extend(
            [
                "本窗口没有检索到符合配置的候选。这可能是元数据收录延迟，不代表目标 venue 没有新工作。",
                "",
            ]
        )
    for index, record in enumerate(records, 1):
        reading_depth = "已检索摘要，未做全文精读" if record["abstract"] else "仅元数据"
        lines.extend(
            [
                f"## {index}. {record['title']}",
                "",
                f"- Venue 匹配：{', '.join(sorted(record['venue_labels']))}",
                f"- 来源名称：{record['venue'] or '未提供'}",
                f"- 日期：{record['date'] or '未提供'}",
                f"- 主题：{', '.join(sorted(record['topics']))}",
                f"- 检索优先级：{priority(record)}/100",
                f"- 阅读深度：{reading_depth}",
                f"- 数据来源：{', '.join(sorted(record['sources']))}",
                f"- DOI：{record['doi'] or '未提供'}",
                f"- 链接：{record['url'] or '未提供'}",
                "",
            ]
        )
    if warnings:
        lines.extend(["## 检索警告", ""])
        lines.extend(f"- {warning}" for warning in warnings)
        lines.append("")
    lines.extend(
        [
            "## 后续精读字段",
            "",
            "workload、硬件架构、memory/dataflow、基线、验证层级、关键结果、局限、对 TVSim/3D/SNN 的借鉴点。",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="检索目标 venue 的 AI 加速器公开元数据并生成候选 Markdown。"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=script_dir.parent / "config" / "literature_monitor.json",
    )
    parser.add_argument("--days", type=int, default=None, help="包含结束日期在内的检索天数。")
    parser.add_argument("--end-date", type=date.fromisoformat, default=None)
    parser.add_argument("--sources", default="openalex,crossref")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    days = args.days if args.days is not None else int(config["lookback_days"])
    if days < 1:
        raise ValueError("--days must be at least 1")
    end_date = args.end_date or datetime.now(ZoneInfo("Asia/Shanghai")).date()
    start_date = end_date - timedelta(days=days - 1)
    selected_sources = []
    for source in args.sources.split(","):
        source = source.strip().lower()
        if source not in SEARCHERS:
            raise ValueError(f"Unsupported source: {source}")
        if source not in selected_sources:
            selected_sources.append(source)
    if not selected_sources:
        raise ValueError("At least one source is required")

    merged: dict[str, dict[str, Any]] = {}
    warnings = []
    successful_sources = []
    query_parallelism = int(config.get("query_parallelism", 4))
    if query_parallelism < 1:
        raise ValueError("query_parallelism must be at least 1")
    queries = config["queries"]
    for source in selected_sources:
        source_had_success = False
        for offset in range(0, len(queries), query_parallelism):
            batch = queries[offset : offset + query_parallelism]
            failures = 0
            with ThreadPoolExecutor(max_workers=query_parallelism) as executor:
                futures = {
                    executor.submit(
                        SEARCHERS[source], query, start_date, end_date, config
                    ): query
                    for query in batch
                }
                for future in as_completed(futures):
                    query = futures[future]
                    try:
                        records = future.result()
                    except (RuntimeError, ValueError) as exc:
                        warnings.append(f"{source} / {query['topic']}: {exc}")
                        failures += 1
                        continue
                    source_had_success = True
                    for record in records:
                        prepared = prepare_record(record, config["venues"])
                        if prepared is None:
                            continue
                        key = record_key(prepared)
                        if key in merged:
                            merge_record(merged[key], prepared)
                        else:
                            merged[key] = prepared
            if failures == len(batch):
                warnings.append(f"{source}: skipped remaining queries after a failed batch")
                break
        if source_had_success:
            successful_sources.append(source)

    if not successful_sources:
        details = "\n".join(warnings)
        raise RuntimeError("All literature sources failed:\n" + details)

    records = sorted(
        merged.values(),
        key=lambda record: (-priority(record), record["date"], normalize_text(record["title"])),
        reverse=False,
    )
    limit = args.max_candidates
    if limit is None:
        limit = int(config["max_candidates"])
    if limit < 0:
        raise ValueError("--max-candidates cannot be negative")
    records = records[:limit]
    digest = render_digest(records, start_date, end_date, successful_sources, warnings)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(digest, encoding="utf-8")
    else:
        sys.stdout.write(digest)
    print(
        f"Literature monitor: {len(records)} candidates; "
        f"sources={','.join(successful_sources)}; warnings={len(warnings)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
