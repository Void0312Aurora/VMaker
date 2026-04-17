from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


ROOT_DIR = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT_DIR / "configs" / "schema" / "gamekee_dataset.sql"


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return _load_json(path)


def _derive_display_name(title: str) -> str:
    if not title:
        return ""
    name = title.split("_", 1)[0].split("|", 1)[0].strip()
    if name.startswith("碧蓝档案"):
        name = name[len("碧蓝档案") :].strip()
    return name


def _split_variant(display_name: str) -> tuple[str, str]:
    match = re.match(r"^(?P<base>.+?)[（(](?P<variant>.+?)[）)]$", display_name)
    if not match:
        return display_name, ""
    return match.group("base").strip(), match.group("variant").strip()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_database(db_path: str | Path) -> Path:
    db_path = Path(db_path).expanduser().resolve()
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    conn = _connect(db_path)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()
    return db_path


def _asset_record(record: dict[str, Any] | None) -> dict[str, Any]:
    record = record or {}
    metadata = {
        key: value
        for key, value in record.items()
        if key not in {"source_url", "local_path", "content_type", "size_bytes"}
    }
    return {
        "source_url": _text(record.get("source_url")),
        "local_path": _text(record.get("local_path")),
        "content_type": _text(record.get("content_type")),
        "size_bytes": int(record.get("size_bytes") or 0),
        "metadata_json": _json_text(metadata),
    }


def _fallback_records(urls: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "source_url": _text(url),
            "local_path": "",
            "content_type": "",
            "size_bytes": 0,
            "metadata_json": "{}",
        }
        for url in urls
    ]


def _insert_media_asset(
    conn: sqlite3.Connection,
    *,
    character_page_id: int,
    asset_role: str,
    asset_type: str,
    sort_order: int,
    source_url: str = "",
    local_path: str = "",
    content_type: str = "",
    size_bytes: int = 0,
    label: str = "",
    language: str = "",
    category_name: str = "",
    gallery_group_id: int | None = None,
    metadata_json: str = "{}",
) -> None:
    conn.execute(
        """
        INSERT INTO media_assets (
            character_page_id,
            gallery_group_id,
            asset_role,
            asset_type,
            label,
            language,
            category_name,
            source_url,
            local_path,
            content_type,
            size_bytes,
            sort_order,
            metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            character_page_id,
            gallery_group_id,
            asset_role,
            asset_type,
            label,
            language,
            category_name,
            source_url,
            local_path,
            content_type,
            size_bytes,
            sort_order,
            metadata_json,
        ),
    )


def _insert_gallery_group(
    conn: sqlite3.Connection,
    *,
    character_page_id: int,
    gallery_scope: str,
    label: str,
    sort_order: int,
    notes: dict[str, Any] | None = None,
) -> int:
    cursor = conn.execute(
        """
        INSERT INTO gallery_groups (
            character_page_id,
            gallery_scope,
            label,
            sort_order,
            notes_json
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            character_page_id,
            gallery_scope,
            label,
            sort_order,
            _json_text(notes or {}),
        ),
    )
    return int(cursor.lastrowid)


def _insert_profile_fields(
    conn: sqlite3.Connection,
    character_page_id: int,
    student_profile: dict[str, Any],
) -> None:
    for field_group, payload_key in (("detail", "detail_fields"), ("description", "description_fields")):
        fields = student_profile.get(payload_key, {})
        for index, (field_key, field_value) in enumerate(fields.items(), start=1):
            conn.execute(
                """
                INSERT INTO profile_fields (
                    character_page_id,
                    field_group,
                    field_key,
                    field_value,
                    sort_order
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    character_page_id,
                    field_group,
                    _text(field_key),
                    _text(field_value),
                    index,
                ),
            )


def _insert_weapon(conn: sqlite3.Connection, character_page_id: int, weapon: dict[str, Any]) -> None:
    if not weapon:
        return
    conn.execute(
        """
        INSERT INTO weapons (character_page_id, name, description)
        VALUES (?, ?, ?)
        """,
        (
            character_page_id,
            _text(weapon.get("name")),
            _text(weapon.get("description")),
        ),
    )


def _insert_love_item(conn: sqlite3.Connection, character_page_id: int, love_item: dict[str, Any]) -> None:
    if not love_item:
        return
    conn.execute(
        """
        INSERT INTO love_items (character_page_id, name, description)
        VALUES (?, ?, ?)
        """,
        (
            character_page_id,
            _text(love_item.get("name")),
            _text(love_item.get("description")),
        ),
    )


def _insert_voice(
    conn: sqlite3.Connection,
    character_page_id: int,
    voice: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    if not voice:
        return

    conn.execute(
        """
        INSERT INTO voice_metadata (character_page_id, voice_actors_json, alignment_note, warnings_json)
        VALUES (?, ?, ?, ?)
        """,
        (
            character_page_id,
            _json_text(voice.get("voice_actors", {})),
            _text(voice.get("alignment_note")),
            _json_text(voice.get("warnings", [])),
        ),
    )

    manifest_categories = manifest.get("voice", {}).get("categories", [])
    for category_index, category in enumerate(voice.get("categories", []), start=1):
        category_name = _text(category.get("category"))
        category_cursor = conn.execute(
            """
            INSERT INTO voice_categories (character_page_id, category_name, sort_order)
            VALUES (?, ?, ?)
            """,
            (character_page_id, category_name, category_index),
        )
        voice_category_id = int(category_cursor.lastrowid)
        manifest_items = manifest_categories[category_index - 1].get("items", []) if category_index <= len(manifest_categories) else []

        for item_index, item in enumerate(category.get("items", []), start=1):
            manifest_item = manifest_items[item_index - 1] if item_index <= len(manifest_items) else {}
            jp_asset = _asset_record(manifest_item.get("jp_audio"))
            cn_asset = _asset_record(manifest_item.get("cn_audio"))
            conn.execute(
                """
                INSERT INTO voice_lines (
                    voice_category_id,
                    title,
                    sort_order,
                    jp_text,
                    zh_display_text,
                    zh_official_translation,
                    jp_audio_url,
                    cn_audio_url,
                    jp_audio_local_path,
                    cn_audio_local_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    voice_category_id,
                    _text(item.get("title")),
                    item_index,
                    _text(item.get("jp_text")),
                    _text(item.get("zh_display_text")),
                    _text(item.get("zh_official_translation")),
                    _text(item.get("jp_audio_url")) or jp_asset["source_url"],
                    _text(item.get("cn_audio_url")) or cn_asset["source_url"],
                    jp_asset["local_path"],
                    cn_asset["local_path"],
                ),
            )

            if _text(item.get("jp_audio_url")) or jp_asset["local_path"]:
                _insert_media_asset(
                    conn,
                    character_page_id=character_page_id,
                    asset_role="voice_audio",
                    asset_type="audio",
                    sort_order=item_index,
                    source_url=_text(item.get("jp_audio_url")) or jp_asset["source_url"],
                    local_path=jp_asset["local_path"],
                    content_type=jp_asset["content_type"],
                    size_bytes=jp_asset["size_bytes"],
                    label=_text(item.get("title")),
                    language="jp",
                    category_name=category_name,
                    metadata_json=jp_asset["metadata_json"],
                )
            if _text(item.get("cn_audio_url")) or cn_asset["local_path"]:
                _insert_media_asset(
                    conn,
                    character_page_id=character_page_id,
                    asset_role="voice_audio",
                    asset_type="audio",
                    sort_order=item_index,
                    source_url=_text(item.get("cn_audio_url")) or cn_asset["source_url"],
                    local_path=cn_asset["local_path"],
                    content_type=cn_asset["content_type"],
                    size_bytes=cn_asset["size_bytes"],
                    label=_text(item.get("title")),
                    language="cn",
                    category_name=category_name,
                    metadata_json=cn_asset["metadata_json"],
                )


def _insert_generic_asset_group(
    conn: sqlite3.Connection,
    *,
    character_page_id: int,
    asset_role: str,
    asset_type: str,
    records: list[dict[str, Any]],
    label: str = "",
    category_name: str = "",
) -> None:
    for index, record in enumerate(records, start=1):
        asset = _asset_record(record)
        _insert_media_asset(
            conn,
            character_page_id=character_page_id,
            asset_role=asset_role,
            asset_type=asset_type,
            sort_order=index,
            source_url=asset["source_url"],
            local_path=asset["local_path"],
            content_type=asset["content_type"],
            size_bytes=asset["size_bytes"],
            label=label,
            category_name=category_name,
            metadata_json=asset["metadata_json"],
        )


def _insert_tj_assets(
    conn: sqlite3.Connection,
    character_page_id: int,
    images: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    manifest_images = manifest.get("images", {})

    weapon_manifest = manifest_images.get("weapon", {})
    if weapon_manifest.get("main_texture"):
        _insert_generic_asset_group(
            conn,
            character_page_id=character_page_id,
            asset_role="weapon_main_texture",
            asset_type="image",
            records=[weapon_manifest.get("main_texture")],
        )
    elif images.get("weapon", {}).get("main_texture_url"):
        _insert_generic_asset_group(
            conn,
            character_page_id=character_page_id,
            asset_role="weapon_main_texture",
            asset_type="image",
            records=_fallback_records([images["weapon"]["main_texture_url"]]),
        )

    for field_name, asset_role in (
        ("gift_preference_image_urls", "gift_preference"),
        ("interactive_furniture_image_urls", "interactive_furniture"),
    ):
        records = manifest_images.get(field_name) or _fallback_records(images.get(field_name, []))
        if records:
            _insert_generic_asset_group(
                conn,
                character_page_id=character_page_id,
                asset_role=asset_role,
                asset_type="image",
                records=records,
            )

    gallery = images.get("gallery", {})
    gallery_notes = gallery.get("notes", [])
    preview_records = manifest_images.get("gallery_preview") or _fallback_records(gallery.get("preview_image_urls", []))
    if preview_records:
        preview_group_id = _insert_gallery_group(
            conn,
            character_page_id=character_page_id,
            gallery_scope="gallery_preview",
            label="preview",
            sort_order=1,
            notes={"notes": gallery_notes},
        )
        for index, record in enumerate(preview_records, start=1):
            asset = _asset_record(record)
            _insert_media_asset(
                conn,
                character_page_id=character_page_id,
                gallery_group_id=preview_group_id,
                asset_role="gallery_preview",
                asset_type="image",
                sort_order=index,
                source_url=asset["source_url"],
                local_path=asset["local_path"],
                content_type=asset["content_type"],
                size_bytes=asset["size_bytes"],
                label="preview",
                metadata_json=asset["metadata_json"],
            )

    manifest_sections = {
        _text(section.get("label")): section for section in manifest_images.get("gallery", [])
    }
    for section_index, section in enumerate(gallery.get("sections", []), start=1):
        label = _text(section.get("label"))
        notes = {}
        if section.get("external_urls"):
            notes["external_urls"] = section["external_urls"]
        if section.get("expression_sets"):
            notes["expression_sets"] = section["expression_sets"]
        group_id = _insert_gallery_group(
            conn,
            character_page_id=character_page_id,
            gallery_scope="gallery",
            label=label,
            sort_order=section_index,
            notes=notes,
        )
        manifest_section = manifest_sections.get(label, {})
        image_records = manifest_section.get("images") or _fallback_records(section.get("image_urls", []))
        video_records = manifest_section.get("videos") or _fallback_records(section.get("video_urls", []))
        for asset_index, record in enumerate(image_records, start=1):
            asset = _asset_record(record)
            _insert_media_asset(
                conn,
                character_page_id=character_page_id,
                gallery_group_id=group_id,
                asset_role="gallery_image",
                asset_type="image",
                sort_order=asset_index,
                source_url=asset["source_url"],
                local_path=asset["local_path"],
                content_type=asset["content_type"],
                size_bytes=asset["size_bytes"],
                label=label,
                metadata_json=asset["metadata_json"],
            )
        for asset_index, record in enumerate(video_records, start=1):
            asset = _asset_record(record)
            _insert_media_asset(
                conn,
                character_page_id=character_page_id,
                gallery_group_id=group_id,
                asset_role="gallery_video",
                asset_type="video",
                sort_order=asset_index,
                source_url=asset["source_url"],
                local_path=asset["local_path"],
                content_type=asset["content_type"],
                size_bytes=asset["size_bytes"],
                label=label,
                metadata_json=asset["metadata_json"],
            )


def _insert_article_assets(
    conn: sqlite3.Connection,
    character_page_id: int,
    images: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    manifest_images = manifest.get("images", {})

    profile_record = manifest_images.get("profile_image")
    if profile_record:
        _insert_generic_asset_group(
            conn,
            character_page_id=character_page_id,
            asset_role="profile_image",
            asset_type="image",
            records=[profile_record],
        )
    elif images.get("profile_image_url"):
        _insert_generic_asset_group(
            conn,
            character_page_id=character_page_id,
            asset_role="profile_image",
            asset_type="image",
            records=_fallback_records([images["profile_image_url"]]),
        )

    manifest_sections = {
        _text(section.get("label")): section for section in manifest_images.get("gallery", [])
    }
    for section_index, section in enumerate(images.get("gallery_images", []), start=1):
        label = _text(section.get("label"))
        group_id = _insert_gallery_group(
            conn,
            character_page_id=character_page_id,
            gallery_scope="gallery",
            label=label,
            sort_order=section_index,
        )
        image_records = manifest_sections.get(label, {}).get("images") or _fallback_records(section.get("image_urls", []))
        for asset_index, record in enumerate(image_records, start=1):
            asset = _asset_record(record)
            _insert_media_asset(
                conn,
                character_page_id=character_page_id,
                gallery_group_id=group_id,
                asset_role="gallery_image",
                asset_type="image",
                sort_order=asset_index,
                source_url=asset["source_url"],
                local_path=asset["local_path"],
                content_type=asset["content_type"],
                size_bytes=asset["size_bytes"],
                label=label,
                metadata_json=asset["metadata_json"],
            )


def import_sample(
    db_path: str | Path,
    sample_path: str | Path,
) -> int:
    db_path = init_database(db_path)
    sample_path = Path(sample_path).expanduser().resolve()
    payload = _load_json(sample_path)
    manifest_path = sample_path.parent / "resources" / "manifest.json"
    manifest = _load_optional_json(manifest_path)
    parsed = payload.get("parsed", {})
    student_profile = parsed.get("student_profile", {})
    detail_fields = student_profile.get("detail_fields", {})

    title = _text(parsed.get("title"))
    display_name = _derive_display_name(title)
    base_name, variant_name = _split_variant(display_name)
    full_name = _text(detail_fields.get("全名") or detail_fields.get("姓名"))
    external_id = Path(urlparse(_text(payload.get("source_url"))).path).stem

    conn = _connect(db_path)
    try:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.execute("DELETE FROM character_pages WHERE source_url = ?", (_text(payload.get("source_url")),))
        cursor = conn.execute(
            """
            INSERT INTO character_pages (
                source_url,
                external_id,
                page_kind,
                title,
                raw_title,
                rendered_title,
                fetched_at_utc,
                sample_path,
                resources_dir,
                school,
                display_name,
                base_name,
                variant_name,
                full_name,
                sample_json,
                manifest_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _text(payload.get("source_url")),
                external_id,
                _text(parsed.get("page_kind")),
                title,
                _text(payload.get("raw_title")),
                _text(payload.get("rendered_title")),
                _text(payload.get("fetched_at_utc")),
                str(sample_path),
                str(manifest_path.parent.resolve()) if manifest else "",
                _text(student_profile.get("school")),
                display_name,
                base_name,
                variant_name,
                full_name,
                _json_text(payload),
                _json_text(manifest),
            ),
        )
        character_page_id = int(cursor.lastrowid)

        _insert_profile_fields(conn, character_page_id, student_profile)

        if parsed.get("page_kind") == "tj_character":
            _insert_weapon(conn, character_page_id, parsed.get("weapon", {}))
            _insert_love_item(conn, character_page_id, parsed.get("love_item", {}))
            _insert_voice(conn, character_page_id, parsed.get("voice", {}), manifest)
            _insert_tj_assets(conn, character_page_id, parsed.get("images", {}), manifest)
        elif parsed.get("page_kind") == "article_character":
            _insert_article_assets(conn, character_page_id, parsed.get("images", {}), manifest)
        else:
            raise ValueError(f"Unsupported page kind in {sample_path}: {parsed.get('page_kind')}")

        conn.commit()
        return character_page_id
    finally:
        conn.close()


def import_samples(db_path: str | Path, sample_paths: list[str | Path]) -> list[int]:
    return [import_sample(db_path, sample_path) for sample_path in sample_paths]
