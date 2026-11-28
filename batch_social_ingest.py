#!/usr/bin/env python3
"""Batch Social Ingest for AnyClass (Custom tailored for Meta HTML & TikTok JSON exports)
Supports:
  1. Instagram HTML Export:
     - saved_posts.html: extracts URL, Caption, Hashtags, Owner Username, Date
     - liked_posts.html: extracts URL, Caption, Hashtags, Owner, Date
  2. TikTok JSON Export (user_data_tiktok.json):
     - Favorite Videos (FavoriteVideoList)
     - Like List (ItemFavoriteList)
  3. General social URL fallback

Extracts complete context + audio transcripts (0 media kept) and classifies locally (0 tokens generated).
"""

import argparse
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from bs4 import BeautifulSoup

# Import AnyClass core modules
from telegram_bot import extract_media_metadata, load_config, run_decision, synthesize_command

URL_RE = re.compile(r"https?://(?:www\.)?(?:instagram\.com/(?:p|reel)/[A-Za-z0-9_-]+|tiktok\.com/@[A-Za-z0-9_.-]+/video/\d+|vm\.tiktok\.com/[A-Za-z0-9]+|youtube\.com/watch\?v=[A-Za-z0-9_-]+|youtu\.be/[A-Za-z0-9_-]+|youtube\.com/shorts/[A-Za-z0-9_-]+)")
GENERIC_URL_RE = re.compile(r"https?://[^\s<>\")\]']+")


def parse_instagram_html(file_path: Path):
    """Parse Instagram saved_posts.html or liked_posts.html with full caption & owner metadata."""
    items = []
    content_raw = file_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(content_raw, "html.parser")

    # Match each post block (usually in pam _3-95 _2ph- _a6-g uiBoxWhite noborder)
    for div in soup.find_all("div", class_="_a6-p"):
        a = div.find("a", href=re.compile(r"https?://www\.instagram\.com/(?:p|reel)/"))
        if not a:
            continue
        href = a["href"].split("?")[0]

        # Extract caption, owner, date
        caption = ""
        owner = ""
        tds = div.find_all("td")
        for i, td in enumerate(tds):
            txt = td.get_text().strip()
            if txt == "Caption" and i + 1 < len(tds):
                caption = tds[i+1].get_text().strip()
            elif txt == "Username" and i + 1 < len(tds):
                owner = tds[i+1].get_text().strip()

        # Date element
        date_div = div.find_parent("div", class_="pam").find_next_sibling("div", class_="_a6-o") if div.find_parent("div", class_="pam") else None
        date_str = date_div.get_text().strip() if date_div else None

        items.append({
            "url": href,
            "caption": caption,
            "owner": owner,
            "date_str": date_str,
            "source": file_path.name
        })

    # If structured block parsing missed items, fall back to all links
    if not items:
        for a in soup.find_all("a", href=re.compile(r"https?://www\.instagram\.com/(?:p|reel)/")):
            href = a["href"].split("?")[0]
            items.append({"url": href, "source": file_path.name})

    return items


def parse_tiktok_json(file_path: Path):
    """Parse TikTok user_data_tiktok.json (Favorite Videos & Likes)."""
    items = []
    try:
        data = json.loads(file_path.read_text(encoding="utf-8", errors="replace"))
        lf = data.get("Likes and Favorites", {})

        # 1. Favorite Videos
        fav_list = (lf.get("Favorite Videos") or {}).get("FavoriteVideoList", [])
        for entry in fav_list:
            link = entry.get("Link") or entry.get("VideoLink")
            date_str = entry.get("Date")
            if link:
                items.append({
                    "url": link.strip(),
                    "date_str": date_str,
                    "kind": "tiktok_favorite",
                    "source": file_path.name
                })

        # 2. Like List
        like_list = (lf.get("Like List") or {}).get("ItemFavoriteList", [])
        for entry in like_list:
            link = entry.get("link") or entry.get("Link")
            date_str = entry.get("date") or entry.get("Date")
            if link:
                items.append({
                    "url": link.strip(),
                    "date_str": date_str,
                    "kind": "tiktok_like",
                    "source": file_path.name
                })
    except Exception as e:
        print(f"Errore parsing TikTok JSON: {e}")

    return items


def extract_links_from_file(file_path: Path):
    """Router for all supported export file types."""
    p_name = file_path.name.lower()
    if "instagram" in str(file_path).lower() and file_path.suffix.lower() in [".html", ".htm"]:
        return parse_instagram_html(file_path)
    elif "tiktok" in p_name and file_path.suffix.lower() == ".json":
        return parse_tiktok_json(file_path)
    elif file_path.suffix.lower() in [".html", ".htm"]:
        return parse_instagram_html(file_path)
    elif file_path.suffix.lower() == ".json":
        # Generic JSON check
        items = parse_tiktok_json(file_path)
        if not items:
            raw = file_path.read_text(encoding="utf-8", errors="replace")
            for u in set(URL_RE.findall(raw)):
                items.append({"url": u, "source": file_path.name})
        return items
    else:
        # Fallback TXT / CSV / regex
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        items = []
        for u in set(URL_RE.findall(raw) or GENERIC_URL_RE.findall(raw)):
            items.append({"url": u, "source": file_path.name})
        return items


def load_existing_urls(results_file: Path):
    seen = set()
    if results_file.is_file():
        with open(results_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        for u in rec.get("urls", []):
                            seen.add(u.split("?")[0])
                    except Exception:
                        pass
    return seen


def process_social_export(input_path: Path, limit: int = 0):
    cfg = load_config()
    results_file = Path(cfg["paths"].get("results_file", "./results.jsonl"))
    ytdlp_path = cfg["preprocessing"].get("ytdlp_path", "yt-dlp")

    seen_urls = load_existing_urls(results_file)
    print(f"[*] URL già presenti nel database locale ({results_file.name}): {len(seen_urls)}")

    files_to_parse = []
    if input_path.is_file():
        files_to_parse.append(input_path)
    elif input_path.is_dir():
        for root, dirs, files in os.walk(input_path):
            for f in files:
                ext = Path(f).suffix.lower()
                if ext in [".json", ".html", ".htm", ".txt", ".csv"]:
                    files_to_parse.append(Path(root) / f)

    all_items = []
    for f in files_to_parse:
        items = extract_links_from_file(f)
        all_items.extend(items)
        print(f"[*] {f.name}: trovati {len(items)} link ed elementi.")

    # Deduplicate against batch and database
    unique_items = []
    batch_seen = set()
    for it in all_items:
        u = it["url"].split("?")[0]
        if u not in seen_urls and u not in batch_seen:
            batch_seen.add(u)
            unique_items.append(it)

    print(f"\n[+] Totale elementi unici da elaborare: {len(unique_items)}")
    if limit > 0:
        unique_items = unique_items[:limit]
        print(f"[*] Elaborazione limitata ai primi {limit} elementi.")

    for idx, it in enumerate(unique_items, start=1):
        url = it["url"]
        caption_meta = it.get("caption") or ""
        owner_meta = it.get("owner") or ""
        date_meta = it.get("date_str") or ""

        print(f"\n------------------------------------------------------------")
        print(f"[{idx}/{len(unique_items)}] Ingestion: {url}")
        if owner_meta:
            print(f"       Autore: @{owner_meta}")
        if caption_meta:
            print(f"       Caption: {caption_meta[:80]}...")

        t0 = time.time()
        # Ephemeral media extraction (subtitles or whisper, zero binary media kept)
        media_meta = extract_media_metadata(url, ytdlp_path=ytdlp_path)
        extract_time = round(time.time() - t0, 2)

        # Merge export metadata with online extraction
        evidence_parts = [f"Link sorgente: {url}"]
        if owner_meta:
            evidence_parts.append(f"Autore Instagram/TikTok: @{owner_meta}")
        if caption_meta:
            evidence_parts.append(f"Caption post:\n{caption_meta}")
        if media_meta.get("text_summary"):
            evidence_parts.append(f"\n[Metadati multimediali estratti]:\n{media_meta['text_summary']}")

        state_text = "\n".join(evidence_parts)

        # Local decision model (0 generated tokens)
        t_dec = time.time()
        dec = run_decision(state_text, None, cfg)
        dec_time = round(time.time() - t_dec, 2)

        cmd = synthesize_command(dec, [url], None, "")

        date_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        if date_meta:
            date_iso = f"{date_meta} (export)"

        rec = {
            "id": int(time.time() * 1000) % 10000000,
            "date": date_iso,
            "text": state_text,
            "media": "video_url",
            "urls": [url],
            "domains": [urlparse(url).netloc.removeprefix("www.")],
            "forwarded_from": it.get("source"),
            "file_name": None,
            "photo": None,
            "categoria": dec["categoria"],
            "destinazione": dec["destinazione"],
            "proposta": dec["proposta"],
            "comando": cmd,
            "confidence": dec["confidence"],
            "metodo": f"model:{dec['modello']}",
            "azione_urgente_p": dec["azione_urgente_p"],
            "web_title": media_meta.get("title") or (caption_meta[:50] if caption_meta else None),
            "author": media_meta.get("author") or owner_meta,
            "duration": media_meta.get("duration"),
            "transcript_words": len((media_meta.get("transcript") or "").split())
        }

        with open(results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f" -> Categoria   : {dec['nome_classe']} ({int(dec['confidence']*100)}%)")
        print(f" -> Destinazione: {dec['destinazione']}")
        print(f" -> Pipeline: {extract_time}s estrazione | {dec_time}s decisione | {rec['transcript_words']} parole trascritte")


def main():
    parser = argparse.ArgumentParser(description="AnyClass Batch Social Ingest")
    parser.add_argument("path", type=str, help="Percorso del file o cartella di export")
    parser.add_argument("--limit", type=int, default=0, help="Limita il numero di elementi (0 = tutti)")
    args = parser.parse_args()

    p = Path(args.path)
    if not p.exists():
        print(f"Errore: percorso '{args.path}' non trovato.")
        sys.exit(1)

    process_social_export(p, limit=args.limit)


if __name__ == "__main__":
    main()
