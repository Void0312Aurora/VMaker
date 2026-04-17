from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fetch_gamekee_character_sample import (
    DEFAULT_FIREFOX_BINARY,
    build_sample_payload,
    fetch_raw_html,
    normalize_url,
    slugify_url,
    write_sample_artifacts,
)
from download_gamekee_sample_assets import download_assets_for_sample, build_download_session
from keyframe_studio.gamekee_db import import_sample, import_samples, init_database

DEFAULT_DB_PATH = ROOT_DIR / "outputs" / "gamekee_dataset" / "gamekee.sqlite3"
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "outputs" / "gamekee_dataset_samples"
DEFAULT_INDEX_URL = "https://www.gamekee.com/ba/second/23941"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Discover, crawl, download assets, and import GameKee character samples into SQLite.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init-db", help="Initialize the GameKee dataset database.")
    init_parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")

    discover_parser = subparsers.add_parser("discover-index", help="Discover character URLs from an index page.")
    discover_parser.add_argument("--index-url", default=DEFAULT_INDEX_URL, help="GameKee index URL.")
    discover_parser.add_argument("--limit", type=int, default=None, help="Maximum number of URLs to print.")
    discover_parser.add_argument("--retries", type=int, default=3, help="Retry count for index fetch.")

    import_parser = subparsers.add_parser("import-sample", help="Import existing sample.json files into SQLite.")
    import_parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    import_parser.add_argument("--sample", action="append", required=True, help="Path to sample.json.")

    run_parser = subparsers.add_parser("run", help="Discover or accept URLs, crawl them, download assets, and import them.")
    run_parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="SQLite database path.")
    run_parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Root directory to store fetched sample artifacts.",
    )
    run_parser.add_argument("--url", action="append", default=[], help="Explicit GameKee character URL.")
    run_parser.add_argument(
        "--index-url",
        action="append",
        default=[],
        help="GameKee index URL used to discover /ba/tj/ or /ba/<id>.html pages.",
    )
    run_parser.add_argument("--limit", type=int, default=None, help="Maximum URLs per index page.")
    run_parser.add_argument("--retries", type=int, default=3, help="Retry count for page fetch.")
    run_parser.add_argument("--timeout", type=int, default=90, help="Browser page load timeout in seconds.")
    run_parser.add_argument(
        "--asset-timeout",
        type=int,
        default=45,
        help="HTTP timeout for asset downloads in seconds.",
    )
    run_parser.add_argument(
        "--firefox-binary",
        default=DEFAULT_FIREFOX_BINARY,
        help="Firefox binary used by Selenium for rendered capture.",
    )
    run_parser.add_argument(
        "--skip-assets",
        action="store_true",
        help="Do not download assets before importing samples.",
    )
    return parser


def unique_preserve_order(items: Iterable[str]) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        results.append(item)
    return results


def discover_character_urls(index_url: str, retries: int = 3, limit: int | None = None) -> list[str]:
    html = fetch_raw_html(index_url, retries)
    matches = unique_preserve_order(re.findall(r"/ba(?:/tj)?/\d+\.html", html))
    urls = [normalize_url(f"https://www.gamekee.com{match}") for match in matches]
    if limit is not None:
        return urls[:limit]
    return urls


def run_pipeline(args: argparse.Namespace) -> int:
    db_path = init_database(args.db)
    output_root = Path(args.output_root).expanduser().resolve()
    if args.url or args.index_url:
        index_urls = args.index_url
    else:
        index_urls = [DEFAULT_INDEX_URL]
    discovered_urls: list[str] = []
    for index_url in index_urls:
        discovered_urls.extend(discover_character_urls(index_url, retries=args.retries, limit=args.limit))
    target_urls = unique_preserve_order([*args.url, *discovered_urls])
    if not target_urls:
        raise SystemExit("No GameKee URLs provided or discovered.")

    download_session = None if args.skip_assets else build_download_session()
    try:
        for url in target_urls:
            output_dir = output_root / f"gamekee_sample_{slugify_url(url)}"
            sample, raw_html, rendered = build_sample_payload(
                url=url,
                firefox_binary=args.firefox_binary,
                retries=args.retries,
                timeout=args.timeout,
            )
            sample_path = write_sample_artifacts(output_dir, sample, raw_html, rendered)
            if not args.skip_assets:
                download_assets_for_sample(sample_path, timeout=args.asset_timeout, session=download_session)
            import_sample(db_path, sample_path)
            print(sample_path)
    finally:
        if download_session is not None:
            download_session.close()
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "init-db":
        print(init_database(args.db))
        return 0
    if args.command == "discover-index":
        for url in discover_character_urls(args.index_url, retries=args.retries, limit=args.limit):
            print(url)
        return 0
    if args.command == "import-sample":
        init_database(args.db)
        for sample_id in import_samples(args.db, args.sample):
            print(sample_id)
        return 0
    if args.command == "run":
        return run_pipeline(args)
    raise SystemExit(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
