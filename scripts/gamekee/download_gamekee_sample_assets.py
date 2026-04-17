from __future__ import annotations

import argparse
import json
import mimetypes
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests


USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:136.0) "
    "Gecko/20100101 Firefox/136.0"
)
REFERER = "https://www.gamekee.com/"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download categorized assets referenced by GameKee sample.json files."
    )
    parser.add_argument(
        "--sample",
        action="append",
        required=True,
        help="Path to a sample.json file. Pass multiple times for multiple samples.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=45,
        help="HTTP timeout in seconds.",
    )
    return parser


def sanitize_component(value: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", value.strip(), flags=re.UNICODE)
    cleaned = cleaned.strip("._")
    return cleaned or "item"


def extension_from_url(url: str, content_type: str = "") -> str:
    path_ext = Path(urlparse(url).path).suffix.lower()
    if path_ext:
        return path_ext
    guessed = mimetypes.guess_extension(content_type.split(";")[0].strip()) if content_type else None
    return guessed or ".bin"


def normalize_url(url: str) -> str:
    if url.startswith("//"):
        return f"https:{url}"
    return url


def find_existing_destination(destination: Path) -> Path | None:
    if destination.exists():
        return destination
    if destination.suffix:
        return None
    matches = sorted(destination.parent.glob(f"{destination.name}.*"))
    return matches[0] if matches else None


def download_file(session: requests.Session, url: str, destination: Path, timeout: int) -> dict[str, Any]:
    url = normalize_url(url)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = find_existing_destination(destination)
    if existing is not None:
        return {
            "source_url": url,
            "local_path": str(existing),
            "content_type": mimetypes.guess_type(existing.name)[0] or "",
            "size_bytes": existing.stat().st_size,
            "skipped": True,
        }
    last_error: str = ""
    for attempt in range(3):
        try:
            response = requests.get(
                url,
                headers=dict(session.headers),
                timeout=timeout,
                stream=True,
            )
            response.raise_for_status()
            extension = extension_from_url(url, response.headers.get("content-type", ""))
            final_destination = destination
            if final_destination.suffix.lower() != extension and final_destination.suffix == "":
                final_destination = final_destination.with_suffix(extension)
            with final_destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 64):
                    if chunk:
                        handle.write(chunk)
            return {
                "source_url": url,
                "local_path": str(final_destination),
                "content_type": response.headers.get("content-type", ""),
                "size_bytes": final_destination.stat().st_size,
            }
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1 + attempt)
    return {
        "source_url": url,
        "local_path": "",
        "content_type": "",
        "size_bytes": 0,
        "error": last_error,
    }


def download_image_group(
    session: requests.Session,
    urls: list[str],
    target_dir: Path,
    prefix: str,
    timeout: int,
    ) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, url in enumerate(urls, start=1):
        base_name = f"{index:02d}_{sanitize_component(prefix)}"
        destination = target_dir / base_name
        record = download_file(session, url, destination, timeout)
        records.append(record)
    return records


def download_media_group(
    session: requests.Session,
    urls: list[str],
    target_dir: Path,
    prefix: str,
    timeout: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, url in enumerate(urls, start=1):
        destination = target_dir / f"{index:02d}_{sanitize_component(prefix)}"
        records.append(download_file(session, url, destination, timeout))
    return records


def download_tj_assets(
    session: requests.Session,
    sample_path: Path,
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    parsed = payload["parsed"]
    images = parsed.get("images", {})
    voice = parsed.get("voice", {})
    resources_dir = sample_path.parent / "resources"
    manifest: dict[str, Any] = {
        "sample_path": str(sample_path),
        "page_kind": parsed.get("page_kind"),
        "downloaded_at": payload.get("fetched_at_utc"),
        "images": {},
        "voice": {
            "voice_actors": voice.get("voice_actors", {}),
            "alignment_note": voice.get("alignment_note", ""),
            "categories": [],
        },
    }

    weapon = images.get("weapon", {})
    weapon_group: dict[str, Any] = {}
    if weapon.get("main_texture_url"):
        weapon_group["main_texture"] = download_file(
            session,
            weapon["main_texture_url"],
            resources_dir / "images" / "weapon" / "main_texture" / "weapon_main_texture",
            timeout,
        )
    if weapon_group:
        manifest["images"]["weapon"] = weapon_group

    for field_name, folder_name in [
        ("gift_preference_image_urls", "gift_preference"),
        ("interactive_furniture_image_urls", "interactive_furniture"),
    ]:
        urls = images.get(field_name, [])
        if urls:
            manifest["images"][field_name] = download_image_group(
                session,
                urls,
                resources_dir / "images" / folder_name,
                folder_name,
                timeout,
            )

    gallery = images.get("gallery", {})
    gallery_records: list[dict[str, Any]] = []
    preview_image_urls = gallery.get("preview_image_urls", [])
    if preview_image_urls:
        manifest["images"]["gallery_preview"] = download_image_group(
            session,
            preview_image_urls,
            resources_dir / "images" / "gallery_preview",
            "gallery_preview",
            timeout,
        )
    for section_index, section in enumerate(gallery.get("sections", []), start=1):
        label = section.get("label", f"section_{section_index}")
        folder_name = f"{section_index:02d}_{sanitize_component(label)}"
        section_record: dict[str, Any] = {"label": label}
        image_urls = section.get("image_urls", [])
        video_urls = section.get("video_urls", [])
        external_urls = section.get("external_urls", [])
        if image_urls:
            section_record["images"] = download_image_group(
                session,
                image_urls,
                resources_dir / "images" / "gallery" / folder_name,
                label,
                timeout,
            )
        if video_urls:
            section_record["videos"] = download_media_group(
                session,
                video_urls,
                resources_dir / "video" / "gallery" / folder_name,
                label,
                timeout,
            )
        if external_urls:
            section_record["external_urls"] = external_urls
        if len(section_record) > 1:
            gallery_records.append(section_record)
    if gallery_records:
        manifest["images"]["gallery"] = gallery_records

    for category_index, category in enumerate(voice.get("categories", []), start=1):
        category_name = sanitize_component(category.get("category", f"category_{category_index}"))
        category_record = {
            "category": category.get("category", ""),
            "items": [],
        }
        for item_index, item in enumerate(category.get("items", []), start=1):
            title = item.get("title", f"item_{item_index}")
            item_name = f"{item_index:02d}_{sanitize_component(title)}"
            item_record = {
                "title": title,
                "jp_text": item.get("jp_text", ""),
                "zh_display_text": item.get("zh_display_text", ""),
                "zh_official_translation": item.get("zh_official_translation", ""),
            }
            jp_audio = item.get("jp_audio_url")
            cn_audio = item.get("cn_audio_url")
            if jp_audio:
                item_record["jp_audio"] = download_file(
                    session,
                    jp_audio,
                    resources_dir / "audio" / "jp" / category_name / item_name,
                    timeout,
                )
            if cn_audio:
                item_record["cn_audio"] = download_file(
                    session,
                    cn_audio,
                    resources_dir / "audio" / "cn" / category_name / item_name,
                    timeout,
                )
            category_record["items"].append(item_record)
        manifest["voice"]["categories"].append(category_record)

    return manifest


def download_article_assets(
    session: requests.Session,
    sample_path: Path,
    payload: dict[str, Any],
    timeout: int,
) -> dict[str, Any]:
    parsed = payload["parsed"]
    images = parsed.get("images", {})
    resources_dir = sample_path.parent / "resources"
    manifest: dict[str, Any] = {
        "sample_path": str(sample_path),
        "page_kind": parsed.get("page_kind"),
        "downloaded_at": payload.get("fetched_at_utc"),
        "images": {},
    }

    profile_image_url = images.get("profile_image_url")
    if profile_image_url:
        manifest["images"]["profile_image"] = download_file(
            session,
            profile_image_url,
            resources_dir / "images" / "profile" / "profile_image",
            timeout,
        )

    gallery_records: list[dict[str, Any]] = []
    for index, gallery in enumerate(images.get("gallery_images", []), start=1):
        label = gallery.get("label", f"gallery_{index}")
        image_urls = gallery.get("image_urls", [])
        if not image_urls:
            continue
        gallery_records.append(
            {
                "label": label,
                "images": download_image_group(
                    session,
                    image_urls,
                    resources_dir / "images" / "gallery" / f"{index:02d}_{sanitize_component(label)}",
                    label,
                    timeout,
                ),
            }
        )
    if gallery_records:
        manifest["images"]["gallery"] = gallery_records

    return manifest


def write_manifest(sample_path: Path, manifest: dict[str, Any]) -> None:
    destination = sample_path.parent / "resources" / "manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def build_download_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Referer": REFERER,
            "Connection": "close",
        }
    )
    return session


def download_assets_for_sample(
    sample_path: Path | str,
    timeout: int = 45,
    session: requests.Session | None = None,
) -> Path:
    sample_path = Path(sample_path).expanduser().resolve()
    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    parsed = payload.get("parsed", {})
    page_kind = parsed.get("page_kind")
    owns_session = session is None
    session = session or build_download_session()
    try:
        if page_kind == "tj_character":
            manifest = download_tj_assets(session, sample_path, payload, timeout)
        elif page_kind == "article_character":
            manifest = download_article_assets(session, sample_path, payload, timeout)
        else:
            raise ValueError(f"Unsupported page kind in {sample_path}: {page_kind}")
        write_manifest(sample_path, manifest)
        return sample_path.parent / "resources"
    finally:
        if owns_session:
            session.close()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    session = build_download_session()

    for sample in args.sample:
        print(download_assets_for_sample(sample, timeout=args.timeout, session=session))
    session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
