#!/usr/bin/env python3
"""Batch Social Ingest for AnyClass
Parses exports from Instagram, TikTok, and YouTube (JSON, HTML, CSV, TXT)
and runs the zero-token decision extraction pipeline without saving raw media.

Usage:
  python3 batch_social_ingest.py path/to/export.json
  python3 batch_social_ingest.py path/to/export.html
  python3 batch_social_ingest.py path/to/links.txt
  python3 batch_social_ingest.py --dir path/to/export_folder
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

# Import AnyClass core modules
from telegram_bot import extract_media_metadata, load_config, run_decision, synthesize_command

URL_RE = re.compile(r"https?://(?:www\.)?(?:instagram\.com/(?:p|reel)/[A-Za-z0-9_-]+|tiktok\.com/@[A-Za-z0-9_.-]+/video/\d+|vm\.tiktok\.com/[A-Za-z0-9]+|youtube\.com/watch\?v=[A-Za-z0-9_-]+|youtu\.be/[A-Za-z0-9_-]+|youtube\.com/shorts/[A-Za-z0-9_-]+)")
GENERIC_URL_RE = re.compile(r"https?://[^\s<>\")\]']+")


def extract_links_from_file(file_path: Path):
    """Extract social links and optional metadata/timestamps from different export formats."""
    items = []
    content_raw = file_path.read_text(encoding="utf-8", errors="replace")

    # 1. JSON Export (Instagram saved_posts.json, TikTok user_data.json, etc.)
    if file_path.suffix.lower() == ".json":
        try:
            data = json.loads(content_raw)
            # Instagram Saved / Liked format
            if isinstance(data, dict):
                # Instagram: {"saved_saved_media": [...]}
                for key, val in data.items():
                    if isinstance(val, list):
                        for entry in val:
                            if isinstance(entry, dict):
                                sld = entry.get("string_list_data") or []
                                for s in sld:
                                    href = s.get("href")
                                    ts = s.get("timestamp")
                                    if href and ("instagram.com" in href or "tiktok.com" in href or "youtube.com" in href):
                                        items.append({"url": href, "timestamp": ts, "source": file_path.name})
                                # TikTok format: {"Activity": {"Favorite Videos": {"FavoriteVideoList": [{"Link": ..., "Date": ...}]}}}
                                link = entry.get("Link") or entry.get("VideoLink") or entry.get("href")
                                date_str = entry.get("Date") or entry.get("date")
                                if link:
                                    items.append({"url": link, "date": date_str, "source": file_path.name})
            elif isinstance(data, list):
                for entry in data:
                    if isinstance(entry, dict):
                        link = entry.get("href") or entry.get("link") or entry.get("url")
                        ts = entry.get("timestamp") or entry.get("date")
                        if link:
                            items.append({"url": link, "timestamp": ts, "source": file_path.name})
                    elif isinstance(entry, str) and URL_RE.search(entry):
                        items.append({"url": entry.strip(), "source": file_path.name})
        except Exception as e:
            print(f"[{file_path.name}] Errore parsing JSON strutturato: {e}, estrazione regex fallback.")

    # 2. HTML Export (Instagram saved.html, bookmarks.html)
    elif file_path.suffix.lower() in [".html", ".htm"]:
        # Find <a> tags with href
        a_matches = re.findall(r'<a\s+[^>]*href=["\'](https?://[^"\']+)["\'][^>]*>(.*?)</a>', content_raw, re.I | re.S)
        for href, text in a_matches:
            if URL_RE.search(href) or any(d in href for d in ["instagram.com", "tiktok.com", "youtube.com"]):
                clean_text = re.sub(r"<[^>]+>", " ", text).strip()
                items.append({"url": href, "title_hint": clean_text, "source": file_path.name})

    # 3. Fallback: regex search on whole content
    if not items:
        found_urls = URL_RE.findall(content_raw) or GENERIC_URL_RE.findall(content_raw)
        for u in set(found_urls):
            items.append({"url": u, "source": file_path.name})

    return items


def load_existing_urls(results_file: Path):
    """Load set of already ingested URLs from results.jsonl."""
    seen = set()
    if results_file.is_file():
        with open(results_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        for u in rec.get("urls", []):
                            seen.add(u)
                    except Exception:
                        pass
    return seen


def process_social_export(input_path: Path, limit: int = 0):
    cfg = load_config()
    results_file = Path(cfg["paths"].get("results_file", "./results.jsonl"))
    ytdlp_path = cfg["preprocessing"].get("ytdlp_path", "yt-dlp")

    seen_urls = load_existing_urls(results_file)
    print(f"[*] URL già presenti in {results_file.name}: {len(seen_urls)}")

    files_to_parse = []
    if input_path.is_file():
        files_to_parse.append(input_path)
    elif input_path.is_dir():
        for ext in ["*.json", "*.html", "*.htm", "*.txt", "*.csv"]:
            files_to_parse.extend(list(input_path.glob(ext)))

    all_items = []
    for f in files_to_parse:
        items = extract_links_from_file(f)
        all_items.extend(items)
        print(f"[*] Trovati {len(items)} link in {f.name}")

    # Deduplicate within batch and against database
    unique_items = []
    batch_seen = set()
    for it in all_items:
        u = it["url"].split("?")[0]  # clean tracking params
        if u not in seen_urls and u not in batch_seen:
            batch_seen.add(u)
            unique_items.append(it)

    print(f"[*] Nuovi link unici da elaborare: {len(unique_items)}")
    if limit > 0:
        unique_items = unique_items[:limit]
        print(f"[*] Elaborazione limitata ai primi {limit} elementi.")

    for idx, it in enumerate(unique_items, start=1):
        url = it["url"]
        print(f"\n[{idx}/{len(unique_items)}] Elaborazione: {url}")

        t0 = time.time()
        # 1. Ephemeral extraction (zero media kept)
        media_meta = extract_media_metadata(url, ytdlp_path=ytdlp_path)
        extract_time = round(time.time() - t0, 2)

        # 2. Build decision context
        evidence_parts = [f"Link sorgente: {url}"]
        if media_meta.get("text_summary"):
            evidence_parts.append(media_meta["text_summary"])
        elif it.get("title_hint"):
            evidence_parts.append(f"Nota/Titolo export: {it['title_hint']}")

        state_text = "\n".join(evidence_parts)

        # 3. Local Decision Model (0 generated tokens)
        t_dec = time.time()
        dec = run_decision(state_text, None, cfg)
        dec_time = round(time.time() - t_dec, 2)

        # 4. Synthesize command
        cmd = synthesize_command(dec, [url], None, "")

        # 5. Timestamp formatting
        ts = it.get("timestamp")
        if isinstance(ts, (int, float)):
            date_iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        elif it.get("date"):
            date_iso = str(it["date"])
        else:
            date_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")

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
            "web_title": media_meta.get("title"),
            "author": media_meta.get("author"),
            "duration": media_meta.get("duration"),
            "transcript_words": len((media_meta.get("transcript") or "").split())
        }

        with open(results_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        print(f" -> {dec['nome_classe']} ({int(dec['confidence']*100)}%) -> {dec['destinazione']}")
        print(f"    Estratto in {extract_time}s | Classificato in {dec_time}s | Trascrizione: {rec['transcript_words']} parole")


def main():
    parser = argparse.ArgumentParser(description="AnyClass Batch Social Ingest")
    parser.add_argument("path", type=str, help="Percorso del file export (.json, .html, .txt) o cartella")
    parser.add_argument("--limit", type=int, default=0, help="Limita il numero di video da processare (0 = tutti)")
    args = parser.parse_args()

    p = Path(args.path)
    if not p.exists():
        print(f"Errore: percorso '{args.path}' non trovato.")
        sys.exit(1)

    process_social_export(p, limit=args.limit)


if __name__ == "__main__":
    main()
