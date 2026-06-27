#!/usr/bin/env python3
"""
check_images.py
Visits every <a href> link on a given page, checks all <img> tags on each,
and reports any image returning non-2xx (404, etc).

Usage:
    python3 check_images.py http://35.154.162.175/index.php
    python3 check_images.py http://35.154.162.175/index.php --host naveshahar.com
"""

import sys
import argparse
import platform
import subprocess
import requests
from datetime import datetime
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

def shutdown_computer(delay):
    """Schedule an OS shutdown after `delay` seconds. Cross-platform."""
    system = platform.system()
    print(f"\n⏻ System will shut down in {delay} seconds.")
    try:
        if system == "Windows":
            # Cancel any pending shutdown first, then schedule a new one
            subprocess.run(["shutdown", "/a"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["shutdown", "/s", "/t", str(delay)])
            print("   To cancel, run:  shutdown /a")
        elif system == "Darwin":  # macOS
            minutes = max(1, delay // 60)
            subprocess.run(["sudo", "shutdown", "-h", f"+{minutes}"])
            print("   To cancel, run:  sudo killall shutdown")
        else:  # Linux / other
            minutes = max(1, delay // 60)
            subprocess.run(["shutdown", "-h", f"+{minutes}"])
            print("   To cancel, run:  sudo shutdown -c")
    except FileNotFoundError:
        print("   ⚠️  Could not find a shutdown command on this system.")
    except Exception as e:
        print(f"   ⚠️  Failed to schedule shutdown: {e}")

def make_session(host_override=None):
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (compatible; ImageAudit/1.0)"})
    if host_override:
        s.headers.update({"Host": host_override})
    return s

def get_links(session, url, timeout):
    """Return all href links found on the page."""
    r = session.get(url, timeout=timeout)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "javascript:", "#", "tel:")):
            continue
        full = urljoin(url, href)
        links.add(full)
    return links

def check_images_on_page(session, page_url, timeout):
    """
    Returns (ok_imgs, broken_imgs) where each broken entry is (img_src, status_code_or_error).
    """
    try:
        r = session.get(page_url, timeout=timeout)
        if r.status_code >= 400:
            return [], [(page_url, f"PAGE ITSELF {r.status_code}")]
    except requests.RequestException as e:
        return [], [(page_url, f"PAGE FETCH ERROR: {e}")]

    soup = BeautifulSoup(r.text, "html.parser")
    ok, broken = [], []

    for img in soup.find_all("img"):
        src = img.get("src") or img.get("data-src") or img.get("data-lazy-src")
        if not src:
            broken.append(("[no src]", "missing src attribute"))
            continue
        img_url = urljoin(page_url, src)
        try:
            ir = session.head(img_url, timeout=timeout, allow_redirects=True)
            if ir.status_code == 405:
                ir = session.get(img_url, timeout=timeout, stream=True)
            if ir.status_code >= 400:
                broken.append((img_url, ir.status_code))
            else:
                ok.append(img_url)
        except requests.RequestException as e:
            broken.append((img_url, str(e)))

    return ok, broken

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url", help="Entry page URL, e.g. http://35.154.162.175/index.php")
    parser.add_argument("--host", default=None, help="Override Host header, e.g. naveshahar.com")
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--out", default=None,
                        help="Output .txt file (default: auto-named broken_images_<timestamp>.txt)")
    parser.add_argument("--shutdown", action="store_true",
                        help="Shut down the computer after the audit finishes")
    parser.add_argument("--shutdown-delay", type=int, default=60,
                        help="Seconds to wait before shutting down (default: 60)")
    args = parser.parse_args()

    # Auto-name the output file if not provided
    out_path = args.out or f"broken_images_{datetime.now():%Y%m%d_%H%M%S}.txt"

    session = make_session(args.host)

    print(f"\n🔍 Fetching links from: {args.url}")
    if args.host:
        print(f"   Host header: {args.host}")

    try:
        links = get_links(session, args.url, args.timeout)
    except Exception as e:
        print(f"❌ Failed to load entry page: {e}")
        sys.exit(1)

    # Always include the entry page itself
    links.add(args.url)
    print(f"   Found {len(links)} pages to check\n")

    # Track each broken image URL only once: img_url -> (status, first_page_seen)
    unique_broken = {}
    total_ok = 0
    total_broken = 0          # total occurrences (incl. repeats)

    for i, page in enumerate(sorted(links), 1):
        print(f"  [{i}/{len(links)}] {page}")
        ok, broken = check_images_on_page(session, page, args.timeout)
        total_ok += len(ok)
        total_broken += len(broken)
        for img_url, status in broken:
            if img_url in unique_broken:
                continue                      # already recorded — skip the repeat
            unique_broken[img_url] = (status, page)
            print(f"        ❌ {status}  →  {img_url}")

    print("\n" + "=" * 70)
    print(f"  Pages checked        : {len(links)}")
    print(f"  Images OK            : {total_ok}")
    print(f"  Broken (occurrences) : {total_broken}")
    print(f"  Broken (unique URLs) : {len(unique_broken)}")
    print("=" * 70)

    if not unique_broken:
        print("\n✅ No broken images found.\n")
        # Still write a file so there's always a record
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"Broken image audit — {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            f.write(f"Entry URL : {args.url}\n")
            if args.host:
                f.write(f"Host      : {args.host}\n")
            f.write(f"Pages checked: {len(links)} | Images OK: {total_ok} | Broken: 0\n")
            f.write("\nNo broken images found.\n")
        print(f"💾 Saved report to: {out_path}\n")
    else:
        # Write the UNIQUE broken images to a .txt file for easy extraction
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"Broken image audit — {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            f.write(f"Entry URL : {args.url}\n")
            if args.host:
                f.write(f"Host      : {args.host}\n")
            f.write(f"Pages checked: {len(links)} | Images OK: {total_ok}\n")
            f.write(f"Broken (occurrences): {total_broken} | Broken (unique): {len(unique_broken)}\n")
            f.write("=" * 70 + "\n\n")

            # Detailed: each unique broken image, its status, and where it was first seen
            f.write("UNIQUE BROKEN IMAGES (status | url | first seen on page)\n")
            f.write("-" * 70 + "\n")
            for img_url, (status, first_page) in sorted(unique_broken.items()):
                f.write(f"[{status}] {img_url}\n")
                f.write(f"        first seen on: {first_page}\n")
            f.write("\n")

            # Plain list of just the unique broken URLs — easiest to grep/extract
            f.write("=" * 70 + "\n")
            f.write("BROKEN IMAGE URLS (flat unique list)\n")
            f.write("=" * 70 + "\n")
            for img_url in sorted(unique_broken):
                f.write(f"{img_url}\n")

        print(f"💾 Saved {len(unique_broken)} unique broken images to: {out_path}\n")

    # Auto shutdown if requested
    if args.shutdown:
        shutdown_computer(args.shutdown_delay)

if __name__ == "__main__":
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        print("pip install requests beautifulsoup4")
        sys.exit(1)
    main()