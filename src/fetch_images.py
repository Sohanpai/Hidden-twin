"""Download openly licensed place photos from Wikimedia Commons.

Usage: python -m src.fetch_images --per-place 15
Photos land in data/images/<place_id>/. Check licences before publishing them.
"""
import argparse
import time

import pandas as pd
import requests

from .config import IMAGE_DIR, PLACES_CSV

API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "HiddenTwin-student-project/1.0 (academic use)"}


def search_images(query: str, limit: int):
    params = {
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": f"{query} filetype:bitmap", "gsrlimit": limit * 2,
        "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": 512,
    }
    r = requests.get(API, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {}).values()
    urls = []
    for pg in pages:
        info = (pg.get("imageinfo") or [{}])[0]
        if info.get("mime") in ("image/jpeg", "image/png") and info.get("thumburl"):
            urls.append(info["thumburl"])
    return urls[:limit]


def main(per_place: int):
    places = pd.read_csv(PLACES_CSV)
    for p in places.itertuples():
        out = IMAGE_DIR / p.place_id
        out.mkdir(parents=True, exist_ok=True)
        if len(list(out.glob("*.jpg"))) >= per_place:
            continue
        query = p.name.split("(")[0].strip() + " " + p.state
        try:
            urls = search_images(query, per_place)
        except Exception as exc:
            print(f"{p.place_id}: search failed ({exc})")
            continue
        for i, url in enumerate(urls):
            try:
                img = requests.get(url, headers=HEADERS, timeout=30).content
                (out / f"{i:02d}.jpg").write_bytes(img)
            except Exception:
                pass
            time.sleep(0.2)
        print(f"{p.place_id}: {len(urls)} photos")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-place", type=int, default=15)
    main(ap.parse_args().per_place)
