#!/usr/bin/env python3
"""
check_links.py
Crawls every <a href> on a given entry page (and optionally follows
internal links recursively), then reports any link that returns a
non-2xx response (404, 500, connection error, etc.).

Usage:
    python check_links.py http://35.154.162.175/index.php
    python check_links.py http://35.154.162.175/index.php --host naveshahar.com
    python check_links.py http://35.154.162.175/index.php --deep   # follow internal pages too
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
    system = platform.system()
    print(f"\n⏻ System will shut down in {delay} seconds.")
    try:
        if system == "Windows":
            subprocess.run(["shutdown", "/a"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["shutdown", "/s", "/t", str(delay)])
            print("   To cancel, run:  shutdown /a")
        elif system == "Darwin":
            minutes = max(1, delay // 60)
            subprocess.run(["sudo", "shutdown", "-h", f"+{minutes}"])
            print("   To cancel, run:  sudo killall shutdown")
        else:
            minutes = max(1, delay // 60)
            subprocess.run(["shutdown", "-h", f"+{minutes}"])
            print("   To cancel, run:  sudo shutdown -c")
    except FileNotFoundError:
        print("   Could not find a shutdown command on this system.")
    except Exception as e:
        print(f"   Failed to schedule shutdown: {e}")


def make_session(host_override=None):
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (compatible; LinkAudit/1.0)"})
    if host_override:
        s.headers.update({"Host": host_override})
    return s


def same_host(url, base_url):
    """True if url shares the same netloc as base_url."""
    return urlparse(url).netloc == urlparse(base_url).netloc


def get_links_from_page(session, url, timeout):
    """Return all absolute href links found on the page (skips anchors/mailto/js/tel)."""
    try:
        r = session.get(url, timeout=timeout)
        r.raise_for_status()
    except requests.RequestException:
        return set()
    soup = BeautifulSoup(r.text, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "javascript:", "#", "tel:")):
            continue
        full = urljoin(url, href)
        # Drop fragment
        full = full.split("#")[0]
        if full:
            links.add(full)
    return links


def check_link(session, url, timeout):
    """
    Returns (status, error_message).
    status is the HTTP status code, or None on a connection error.
    error_message is None on success (2xx), otherwise a string.
    """
    try:
        r = session.head(url, timeout=timeout, allow_redirects=True)
        # Some servers reject HEAD — fall back to GET
        if r.status_code == 405:
            r = session.get(url, timeout=timeout, stream=True)
        if r.status_code >= 400:
            return r.status_code, f"HTTP {r.status_code}"
        return r.status_code, None
    except requests.exceptions.ConnectionError as e:
        return None, f"CONNECTION ERROR: {e}"
    except requests.exceptions.Timeout:
        return None, "TIMEOUT"
    except requests.RequestException as e:
        return None, str(e)


def main():
    parser = argparse.ArgumentParser(
        description="Find broken <a href> links on a website."
    )
    parser.add_argument("url", help="Entry page URL, e.g. http://35.154.162.175/index.php")
    parser.add_argument("--host", default=None,
                        help="Override Host header, e.g. naveshahar.com")
    parser.add_argument("--timeout", type=int, default=10,
                        help="Request timeout in seconds (default: 10)")
    parser.add_argument("--deep", action="store_true",
                        help="Also crawl internal pages found on the entry page")
    parser.add_argument("--out", default=None,
                        help="Output file (default: broken_links_<timestamp>.txt)")
    parser.add_argument("--shutdown", action="store_true",
                        help="Shut down the computer after the audit finishes")
    parser.add_argument("--shutdown-delay", type=int, default=60,
                        help="Seconds before shutdown (default: 60)")
    args = parser.parse_args()

    out_path = args.out or f"broken_links_{datetime.now():%Y%m%d_%H%M%S}.txt"
    session = make_session(args.host)

    print(f"\n🔍 Fetching entry page: {args.url}")
    if args.host:
        print(f"   Host header override: {args.host}")
    if args.deep:
        print("   Mode: deep crawl (following internal links)")
    else:
        print("   Mode: single-page (links found on entry page only)")

    # --- Collect pages to audit ---
    try:
        entry_links = get_links_from_page(session, args.url, args.timeout)
    except Exception as e:
        print(f"\n❌ Failed to load entry page: {e}")
        sys.exit(1)

    pages_to_crawl = {args.url}

    if args.deep:
        # Add internal pages discovered on the entry page
        for link in entry_links:
            if same_host(link, args.url):
                pages_to_crawl.add(link)

    print(f"   Crawling {len(pages_to_crawl)} page(s) for links...\n")

    # --- Gather all unique links to check ---
    all_links_to_check = {}  # link_url -> set of pages it appears on

    for page in sorted(pages_to_crawl):
        found = get_links_from_page(session, page, args.timeout)
        for link in found:
            all_links_to_check.setdefault(link, set()).add(page)

    # Always include the entry URL itself in the check
    all_links_to_check.setdefault(args.url, {args.url})

    print(f"   Found {len(all_links_to_check)} unique link(s) to check\n")

    # --- Check each link ---
    broken = {}   # link_url -> (error_message, first_page_seen)
    ok_count = 0

    for i, (link, pages) in enumerate(sorted(all_links_to_check.items()), 1):
        first_page = sorted(pages)[0]
        print(f"  [{i}/{len(all_links_to_check)}] {link}")
        status, error = check_link(session, link, args.timeout)
        if error:
            broken[link] = (error, first_page)
            print(f"        ❌ {error}")
        else:
            ok_count += 1

    # --- Summary ---
    print("\n" + "=" * 70)
    print(f"  Links checked   : {len(all_links_to_check)}")
    print(f"  OK              : {ok_count}")
    print(f"  Broken (unique) : {len(broken)}")
    print("=" * 70)

    # --- Write report ---
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Broken link audit — {datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"Entry URL   : {args.url}\n")
        if args.host:
            f.write(f"Host header : {args.host}\n")
        f.write(f"Mode        : {'deep crawl' if args.deep else 'single-page'}\n")
        f.write(f"Links checked: {len(all_links_to_check)} | OK: {ok_count} | Broken: {len(broken)}\n")
        f.write("=" * 70 + "\n\n")

        if not broken:
            f.write("No broken links found.\n")
            print("\n✅ No broken links found.\n")
        else:
            f.write("BROKEN LINKS (error | url | first seen on page)\n")
            f.write("-" * 70 + "\n")
            for link_url, (error, first_page) in sorted(broken.items()):
                f.write(f"[{error}] {link_url}\n")
                f.write(f"        first seen on: {first_page}\n")
            f.write("\n")

            f.write("=" * 70 + "\n")
            f.write("BROKEN LINK URLS (flat unique list)\n")
            f.write("=" * 70 + "\n")
            for link_url in sorted(broken):
                f.write(f"{link_url}\n")

    print(f"💾 Saved report to: {out_path}\n")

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
