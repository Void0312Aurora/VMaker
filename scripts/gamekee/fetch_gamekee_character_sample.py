from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup, Tag
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.firefox.options import Options
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = ROOT_DIR / "outputs"
DEFAULT_URL = "https://www.gamekee.com/ba/tj/46680.html"
DEFAULT_FIREFOX_BINARY = "/snap/firefox/current/usr/lib/firefox/firefox"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:136.0) "
    "Gecko/20100101 Firefox/136.0"
)
CORE_TJ_TABS = ["角色技能", "学生档案", "语音台词"]
OPTIONAL_TJ_TABS = ["影画鉴赏", "养成模拟"]


@dataclass
class RenderedPage:
    title: str
    html: str
    body_text: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch one GameKee character page sample and export reviewable JSON artifacts."
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help="GameKee character URL. Supports both /ba/tj/<id>.html and /ba/<id>.html styles.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write sample artifacts into. Defaults to outputs/gamekee_sample_<slug>.",
    )
    parser.add_argument(
        "--firefox-binary",
        default=os.environ.get("FIREFOX_BINARY", DEFAULT_FIREFOX_BINARY),
        help="Firefox binary used by Selenium for rendered capture.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retry count for network and browser navigation.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=90,
        help="Page load timeout in seconds.",
    )
    return parser


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def normalize_url(url: str | None) -> str:
    if not url:
        return ""
    if url.startswith("//"):
        return f"https:{url}"
    return url


def slugify_url(url: str) -> str:
    parsed = urlparse(url)
    stem = Path(parsed.path).stem or "gamekee"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")
    return safe or "gamekee"


def page_kind_from_url(url: str) -> str:
    if "/ba/tj/" in url:
        return "tj_character"
    match = re.search(r"/ba/\d+\.html$", urlparse(url).path)
    if match:
        return "article_character"
    return "unknown"


def fetch_raw_html(url: str, retries: int) -> str:
    last_error: Exception | None = None
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Connection": "close"})
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=(15, 45))
            response.raise_for_status()
            return response.text
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc
            time.sleep(2 + attempt)
    assert last_error is not None
    raise last_error


def build_driver(firefox_binary: str) -> webdriver.Firefox:
    options = Options()
    options.add_argument("--headless")
    options.binary_location = firefox_binary
    return webdriver.Firefox(options=options)


def wait_for_page(driver: webdriver.Firefox, url: str, timeout: int, page_kind: str) -> None:
    driver.set_page_load_timeout(timeout)
    driver.get(url)
    wait = WebDriverWait(driver, min(timeout, 45))
    if page_kind == "tj_character":
        wait.until(lambda current_driver: "星野" in current_driver.page_source or "角色技能" in current_driver.page_source)
    else:
        wait.until(
            lambda current_driver: len(current_driver.find_element(By.TAG_NAME, "body").text) > 200
        )


def render_page(url: str, firefox_binary: str, retries: int, timeout: int) -> RenderedPage:
    kind = page_kind_from_url(url)
    last_error: Exception | None = None
    for attempt in range(retries):
        driver: webdriver.Firefox | None = None
        try:
            driver = build_driver(firefox_binary)
            wait_for_page(driver, url, timeout, kind)
            body_text = clean_text(driver.find_element(By.TAG_NAME, "body").text)
            return RenderedPage(
                title=driver.title,
                html=driver.page_source,
                body_text=body_text,
            )
        except Exception as exc:  # pragma: no cover - browser/network dependent
            last_error = exc
            time.sleep(2 + attempt)
        finally:
            if driver is not None:
                driver.quit()
    assert last_error is not None
    raise last_error


def click_tab(driver: webdriver.Firefox, label: str) -> None:
    tab = WebDriverWait(driver, 20).until(
        EC.element_to_be_clickable((By.XPATH, f"//*[normalize-space(text())='{label}']"))
    )
    driver.execute_script("arguments[0].click();", tab)
    time.sleep(2.5)


def wait_for_tj_tab_content(driver: webdriver.Firefox, label: str) -> None:
    wait = WebDriverWait(driver, 25)
    if label == "角色技能":
        wait.until(
            lambda current_driver: "战术镇压" in current_driver.page_source
            and "荷鲁斯之眼" in current_driver.page_source
        )
        return
    if label == "学生档案":
        wait.until(
            lambda current_driver: "小鳥遊 ホシノ" in current_driver.page_source
            and "年龄" in current_driver.page_source
        )
        return
    if label == "语音台词":
        wait.until(
            lambda current_driver: "卡池抽取" in current_driver.page_source
            and "花守ゆみり" in current_driver.page_source
        )
        return
    time.sleep(3)


def render_tj_tabs(
    url: str,
    labels: list[str],
    firefox_binary: str,
    retries: int,
    timeout: int,
) -> tuple[dict[str, RenderedPage], list[str]]:
    last_error: Exception | None = None
    required_labels = set(CORE_TJ_TABS)
    for attempt in range(retries):
        driver: webdriver.Firefox | None = None
        try:
            driver = build_driver(firefox_binary)
            wait_for_page(driver, url, timeout, "tj_character")
            pages: dict[str, RenderedPage] = {}
            warnings: list[str] = []
            current_label = ""
            for label in labels:
                try:
                    if label != current_label:
                        click_tab(driver, label)
                        current_label = label
                    wait_for_tj_tab_content(driver, label)
                    pages[label] = RenderedPage(
                        title=driver.title,
                        html=driver.page_source,
                        body_text=clean_text(driver.find_element(By.TAG_NAME, "body").text),
                    )
                except Exception as exc:  # pragma: no cover - browser/network dependent
                    warnings.append(f"页签 `{label}` 抓取失败: {type(exc).__name__}: {exc}")
                    if label in required_labels:
                        break
            if required_labels.issubset(pages):
                return pages, warnings
        except Exception as exc:  # pragma: no cover - browser/network dependent
            last_error = exc
            time.sleep(2 + attempt)
        finally:
            if driver is not None:
                driver.quit()
    assert last_error is not None
    raise last_error


def unique_cdn_images(soup: BeautifulSoup) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    for img in soup.find_all("img"):
        src = normalize_url(img.get("src") or img.get("data-src"))
        if not src or "cdnimg-v2.gamekee.com" not in src:
            continue
        if src.startswith("data:"):
            continue
        if src in seen:
            continue
        seen.add(src)
        results.append(src)
    return results


def collect_unique_cdn_image_urls(root: Tag | None) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    if root is None:
        return results
    for img in root.find_all("img"):
        src = normalize_url(img.get("src") or img.get("data-src"))
        if not src or src.startswith("data:") or "cdnimg-v2.gamekee.com" not in src:
            continue
        if src in seen:
            continue
        seen.add(src)
        results.append(src)
    return results


def collect_unique_cdn_video_urls(root: Tag | None) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    if root is None:
        return results
    for node in root.find_all(["video", "source"]):
        src = normalize_url(node.get("src"))
        if not src or src.startswith("data:") or "cdnimg-v2.gamekee.com" not in src:
            continue
        if src in seen:
            continue
        seen.add(src)
        results.append(src)
    return results


def collect_unique_http_links(root: Tag | None) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    if root is None:
        return results
    for anchor in root.find_all("a"):
        href = normalize_url(anchor.get("href"))
        if not href or not href.startswith(("http://", "https://")):
            continue
        if href in seen:
            continue
        seen.add(href)
        results.append(href)

    text = clean_text(root.get_text("\n"))
    for match in re.findall(r"https?://[^\s]+", text):
        if match in seen:
            continue
        seen.add(match)
        results.append(match)
    return results


def collect_unique_background_image_urls(root: Tag | None) -> list[str]:
    results: list[str] = []
    seen: set[str] = set()
    if root is None:
        return results
    for node in root.find_all(True):
        style = node.get("style", "")
        for match in re.findall(r'background-image:\s*url\(["\']?([^"\')]+)["\']?\)', style):
            src = normalize_url(match)
            if not src or src.startswith("data:") or "cdnimg-v2.gamekee.com" not in src:
                continue
            if src in seen:
                continue
            seen.add(src)
            results.append(src)
    return results


def parse_translator_labels(root: Tag | None) -> dict[str, str]:
    result: dict[str, str] = {}
    if root is None:
        return result
    for label in root.select(".label"):
        text = clean_text(label.get_text())
        match = re.match(r"^(日配|中配|韩配)\s*-\s*(.+)$", text)
        if match:
            result[match.group(1)] = match.group(2).strip()
    return result


def parse_tj_student_profile(soup: BeautifulSoup) -> dict[str, Any]:
    result: dict[str, Any] = {
        "detail_fields": {},
        "description_fields": {},
        "school": "",
    }
    school = soup.select_one(".xy-name")
    if school is not None:
        result["school"] = clean_text(school.get_text())

    for node in soup.select(".role-detail .detail-list"):
        label = clean_text(node.select_one(".label").get_text() if node.select_one(".label") else "")
        value = clean_text(node.select_one(".value").get_text() if node.select_one(".value") else "")
        if label:
            result["detail_fields"][label] = value

    for node in soup.select(".role-desc .desc-list"):
        raw_label = clean_text(node.select_one(".list-l").get_text() if node.select_one(".list-l") else "")
        label = raw_label.rstrip("：:")
        if not label:
            continue
        if label == "声优":
            continue
        value = clean_text(node.select_one(".list-r").get_text("\n") if node.select_one(".list-r") else "")
        result["description_fields"][label] = value
    return result


def parse_tj_images(profile_soup: BeautifulSoup, skills_soup: BeautifulSoup) -> dict[str, Any]:
    def collect_unique(selector: str, soup: BeautifulSoup) -> list[str]:
        results: list[str] = []
        seen: set[str] = set()
        for img in soup.select(selector):
            src = normalize_url(img.get("src"))
            if not src or "cdnimg-v2.gamekee.com" not in src or src.startswith("data:"):
                continue
            if src in seen:
                continue
            seen.add(src)
            results.append(src)
        return results

    weapon_images = collect_unique(".weapon-box .weapon-logo", skills_soup)
    main_weapon_image = ""
    for src in weapon_images:
        if re.search(r"/w_(?:[3-9]\\d{2}|\\d{4,})/h_", src):
            if not main_weapon_image:
                main_weapon_image = src
    if not main_weapon_image and weapon_images:
        main_weapon_image = weapon_images[0]

    return {
        "weapon": {
            "main_texture_url": main_weapon_image,
        },
        "gift_preference_image_urls": collect_unique(".gifts-box img.gift-img", profile_soup),
        "interactive_furniture_image_urls": collect_unique(".interactive-furniture img", profile_soup),
        "notes": [
            "第一类模板已移除角色立绘概览图与武器图标，仅保留用于构图参考的武器主贴图与明确语义资源。"
        ],
    }


def parse_tj_skills(soup: BeautifulSoup) -> list[dict[str, Any]]:
    skills: list[dict[str, Any]] = []
    for node in soup.select(".skill-list"):
        name = clean_text(node.select_one(".skill-name").get_text() if node.select_one(".skill-name") else "")
        if not name:
            continue
        type_parts = [clean_text(span.get_text()) for span in node.select(".ex-cost span")]
        skill_type = type_parts[0] if type_parts else ""
        cost = ""
        if len(type_parts) > 1:
            cost_match = re.search(r"COST:\s*(\d+)", " ".join(type_parts[1:]))
            cost = cost_match.group(1) if cost_match else " ".join(type_parts[1:])
        skills.append(
            {
                "name": name,
                "type": skill_type,
                "cost": cost,
                "current_level": clean_text(
                    node.select_one(".skill-level-num").get_text() if node.select_one(".skill-level-num") else ""
                ),
                "raw_text": clean_text(node.get_text("\n")),
            }
        )
    return skills


def parse_tj_weapon(soup: BeautifulSoup) -> dict[str, Any]:
    node = soup.select_one(".weapon-box")
    if node is None:
        return {}
    return {
        "name": clean_text(node.select_one(".weapon-name .text").get_text() if node.select_one(".weapon-name .text") else ""),
        "description": clean_text(
            node.select_one(".weapon-description").get_text("\n") if node.select_one(".weapon-description") else ""
        ),
    }


def parse_tj_love_item(soup: BeautifulSoup) -> dict[str, Any]:
    title_node = soup.select_one(".love-products-title")
    desc_node = soup.select_one(".love-products-text")
    if title_node is None and desc_node is None:
        return {}
    return {
        "name": clean_text(title_node.get_text()) if title_node else "",
        "description": clean_text(desc_node.get_text("\n")) if desc_node else "",
    }


def parse_tj_gallery(soup: BeautifulSoup) -> dict[str, Any]:
    gallery_root = soup.select_one(".role-img-box")
    if gallery_root is None:
        return {}

    tab_labels = [
        clean_text(node.get_text())
        for node in gallery_root.select(".tab-box > *")
        if clean_text(node.get_text())
    ]
    sections = gallery_root.select(".img-box > .header-container")
    parsed_sections: list[dict[str, Any]] = []
    preview_image_urls = collect_unique_background_image_urls(soup.select_one(".lh-box .lh-swiper"))
    preview_nav_urls = collect_unique_cdn_image_urls(soup.select_one(".lh-box .nav"))
    for url in preview_nav_urls:
        if url not in preview_image_urls:
            preview_image_urls.append(url)

    for index, section in enumerate(sections):
        label = tab_labels[index] if index < len(tab_labels) else f"section_{index + 1}"
        record: dict[str, Any] = {"label": label}
        image_urls = collect_unique_cdn_image_urls(section)
        video_urls = collect_unique_cdn_video_urls(section)
        external_urls = collect_unique_http_links(section)
        if image_urls:
            record["image_urls"] = image_urls
        if video_urls:
            record["video_urls"] = video_urls
        if external_urls:
            record["external_urls"] = external_urls
        if label == "表情":
            expression_sets = {
                "gallery_top_image_urls": collect_unique_cdn_image_urls(section.select_one(".gallery-top")),
                "change_emoji_image_urls": collect_unique_cdn_image_urls(section.select_one(".change-emoji")),
            }
            expression_sets = {key: value for key, value in expression_sets.items() if value}
            if expression_sets:
                record["expression_sets"] = expression_sets
        if len(record) > 1:
            parsed_sections.append(record)

    return {
        "sections": parsed_sections,
        "preview_image_urls": preview_image_urls,
        "notes": [
            "影画鉴赏按页面栏目顺序绑定资源，优先保留图片与视频原始 URL。",
            "preview_image_urls 来自右侧 lightbox 预览区，可覆盖 909071.png 这类不在左栏分组里的关键立绘。",
            "表情栏目额外暴露了页面中的差分集合，便于按表情资源审阅。",
        ],
    }


def infer_audio_language(audio_id: str, index: int) -> str:
    match = re.search(r"_(jp|cn|kr)_", audio_id)
    if match:
        return match.group(1)
    return f"audio_{index}"


def parse_tj_voice(soup: BeautifulSoup) -> dict[str, Any]:
    voice_root = soup.select_one(".voice-container")
    if voice_root is None:
        return {}
    categories = [clean_text(node.get_text()) for node in voice_root.select(".voice-tab-item")]
    groups = voice_root.select(".voice-list-box .list-group")
    parsed_groups: list[dict[str, Any]] = []
    for index, group in enumerate(groups):
        category = categories[index] if index < len(categories) else f"group_{index}"
        items: list[dict[str, Any]] = []
        for item in group.select(".list-group-item"):
            title = clean_text(
                item.select_one(".item-header-title").get_text() if item.select_one(".item-header-title") else ""
            )
            if not title:
                continue
            audio_sources: dict[str, str] = {}
            for audio_index, dub in enumerate(item.select(".dub-item")):
                audio_tag = dub.find("audio")
                if audio_tag is None:
                    continue
                lang = infer_audio_language(audio_tag.get("id", ""), audio_index)
                src = normalize_url(audio_tag.get("src"))
                if src:
                    audio_sources[lang] = src
            translations: dict[str, str] = {}
            for list_node in item.select(".popover-container .list"):
                name_node = list_node.select_one(".dub-name")
                text_node = list_node.select_one(".dub-txt")
                key = clean_text(name_node.get_text()) if name_node else ""
                key = key.rstrip("：:")
                value = clean_text(text_node.get_text("\n")) if text_node else ""
                if key:
                    translations[key] = value
            if not translations:
                lines = [line for line in clean_text(item.get_text("\n")).splitlines() if line]
                for line_index, line in enumerate(lines[:-1]):
                    if line.endswith("："):
                        translations[line.rstrip("：:")] = lines[line_index + 1]
            items.append(
                {
                    "title": title,
                    "jp_text": translations.get("日文", ""),
                    "zh_display_text": clean_text(
                        item.select_one(".dub-desc").get_text("\n") if item.select_one(".dub-desc") else ""
                    ),
                    "zh_official_translation": translations.get("官翻", ""),
                    "jp_audio_url": audio_sources.get("jp", ""),
                    "cn_audio_url": audio_sources.get("cn", ""),
                }
            )
        parsed_groups.append({"category": category, "items": items})
    warnings = []
    if any(group["items"] for group in parsed_groups):
        if any(item.get("jp_text") and item.get("zh_official_translation") for group in parsed_groups for item in group["items"]):
            warnings.append("语音页已确认可抓到日文文本和官翻文本。")
        if not any(item.get("zh_display_text") for group in parsed_groups for item in group["items"]):
            warnings.append("当前样本未观察到独立的中配/韩配台词文本字段，后续需要继续确认。")
    return {
        "voice_actors": {
            key: value
            for key, value in parse_translator_labels(soup.select_one(".voice-translator")).items()
            if key in {"日配", "中配"}
        },
        "categories": parsed_groups,
        "alignment_note": "当前以 `jp_text` 对应日配音频，以 `zh_display_text` 对应中配音频；`zh_official_translation` 仅作对照，不保证与中配音频逐字一致。",
        "warnings": warnings,
    }


def parse_article_gallery(soup: BeautifulSoup) -> list[dict[str, Any]]:
    labels = [
        clean_text(node.get_text())
        for node in soup.select(".tab-item .item-content")
        if clean_text(node.get_text())
    ]
    panels = soup.select(".tab-container > .container > .tab-panel")
    gallery: list[dict[str, Any]] = []
    for index, panel in enumerate(panels):
        label = labels[index] if index < len(labels) else f"panel_{index + 1}"
        image_urls = collect_unique_cdn_image_urls(panel)
        if not image_urls:
            continue
        gallery.append(
            {
                "label": label,
                "image_urls": image_urls,
            }
        )
    return gallery


def parse_article_character(html: str, rendered_text: str) -> dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    title = clean_text(soup.title.get_text()) if soup.title else ""
    detail_fields: dict[str, str] = {}
    for node in soup.select(".attr-box"):
        pieces = [clean_text(part.get_text()) for part in node.find_all(recursive=False) if clean_text(part.get_text())]
        if len(pieces) >= 2:
            detail_fields[pieces[0]] = pieces[-1]
        else:
            text = clean_text(node.get_text("\n"))
            lines = text.splitlines()
            if len(lines) >= 2:
                detail_fields[lines[0]] = lines[-1]

    description_fields: dict[str, str] = {}
    desc_node = soup.select_one(".cheracter-profile-desc")
    if desc_node is not None:
        desc_text = clean_text(desc_node.get_text("\n"))
        lines = desc_text.splitlines()
        if lines:
            description_fields["个人简介"] = "\n".join(lines[1:]).strip() if lines[0] == "个人简介" else desc_text

    profile_image = normalize_url(
        soup.select_one(".cheracter-profile-main img").get("src") if soup.select_one(".cheracter-profile-main img") else ""
    )
    gallery_images = parse_article_gallery(soup)
    return {
        "page_kind": "article_character",
        "title": title,
        "student_profile": {
            "detail_fields": detail_fields,
            "description_fields": description_fields,
            "school": detail_fields.get("所属", ""),
        },
        "images": {
            "profile_image_url": profile_image,
            "gallery_images": gallery_images,
            "notes": [
                "第二类页面已按画廊标签顺序绑定对应图片集合。",
                "立绘与表情差分资源按栏目拆分，便于直接审阅。"
            ],
        },
        "warnings": [
            "文章型角色页与 /ba/tj/ 图鉴页字段结构不同。",
            "该类页面通常没有图鉴页那种结构化语音页签。"
        ],
    }


def parse_tj_character(
    url: str,
    firefox_binary: str,
    retries: int,
    timeout: int,
) -> dict[str, Any]:
    tab_pages, tab_warnings = render_tj_tabs(
        url,
        CORE_TJ_TABS + OPTIONAL_TJ_TABS,
        firefox_binary,
        retries,
        timeout,
    )

    skills_soup = BeautifulSoup(tab_pages["角色技能"].html, "html.parser")
    profile_soup = BeautifulSoup(tab_pages["学生档案"].html, "html.parser")
    voice_soup = BeautifulSoup(tab_pages["语音台词"].html, "html.parser")

    parsed_images = parse_tj_images(profile_soup, skills_soup)
    if "影画鉴赏" in tab_pages:
        parsed_images["gallery"] = parse_tj_gallery(BeautifulSoup(tab_pages["影画鉴赏"].html, "html.parser"))

    return {
        "page_kind": "tj_character",
        "title": tab_pages["角色技能"].title,
        "student_profile": parse_tj_student_profile(profile_soup),
        "weapon": parse_tj_weapon(skills_soup),
        "love_item": parse_tj_love_item(skills_soup),
        "voice": parse_tj_voice(voice_soup),
        "images": parsed_images,
        "warnings": [
            "图鉴页通过浏览器渲染后解析，站点结构变动时需重新验证选择器。",
            "影画鉴赏已按栏目提取原始媒体资源；养成模拟仍仅保存原始分节文本。"
        ]
        + tab_warnings,
    }


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def build_sample_payload(
    url: str,
    firefox_binary: str,
    retries: int,
    timeout: int,
) -> tuple[dict[str, Any], str, RenderedPage]:
    kind = page_kind_from_url(url)
    if kind == "unknown":
        raise ValueError("Unsupported GameKee URL format.")

    raw_html = fetch_raw_html(url, retries)
    rendered = render_page(url, firefox_binary, retries, timeout)
    sample: dict[str, Any] = {
        "source_url": url,
        "page_kind": kind,
        "fetched_at_utc": utc_now_iso(),
        "raw_title": clean_text(BeautifulSoup(raw_html, "html.parser").title.get_text())
        if BeautifulSoup(raw_html, "html.parser").title
        else "",
        "rendered_title": rendered.title,
    }
    if kind == "tj_character":
        sample["parsed"] = parse_tj_character(url, firefox_binary, retries, timeout)
    else:
        sample["parsed"] = parse_article_character(rendered.html, rendered.body_text)
    return sample, raw_html, rendered


def write_sample_artifacts(
    output_dir: Path,
    sample: dict[str, Any],
    raw_html: str,
    rendered: RenderedPage,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_text(output_dir / "raw.html", raw_html)
    write_text(output_dir / "rendered.html", rendered.html)
    write_text(output_dir / "rendered.txt", rendered.body_text)
    sample_path = output_dir / "sample.json"
    write_text(sample_path, json.dumps(sample, ensure_ascii=False, indent=2))
    return sample_path


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    url = args.url
    if page_kind_from_url(url) == "unknown":
        parser.error("Unsupported GameKee URL format.")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = (DEFAULT_OUTPUT_ROOT / f"gamekee_sample_{slugify_url(url)}").resolve()
    sample, raw_html, rendered = build_sample_payload(url, args.firefox_binary, args.retries, args.timeout)
    write_sample_artifacts(output_dir, sample, raw_html, rendered)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
