#!/usr/bin/env python
"""Check robots.txt for a URL BEFORE you read/collect from a public site, and print a source_log row.

  python src/check_robots.py https://example-university.edu/faq

robots.txt permission is necessary, NOT sufficient: you must still read the site's terms of use yourself and
record the outcome in data/raw/source_log.csv. This project uses public FAQ pages for wording inspiration only:
read manually, never copy text verbatim, never run a scraper unless robots.txt AND the terms allow it.
"""
from __future__ import annotations

import datetime as dt
import sys
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser


def evaluate_robots_text(robots_text: str, url: str, user_agent: str = "*") -> dict:
    """Pure function (testable offline): parse robots.txt content and answer for one URL."""
    rp = RobotFileParser()
    rp.parse(robots_text.splitlines())
    return dict(can_fetch=rp.can_fetch(user_agent, url), crawl_delay=rp.crawl_delay(user_agent))


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    url = argv[1]
    p = urlparse(url)
    robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
    except Exception as e:  # network problem: do NOT assume permission
        sys.exit(f"Could not fetch {robots_url}: {e}\nTreat as NOT permitted until you check manually.")
    allowed = rp.can_fetch("*", url)
    print(f"robots.txt : {robots_url}")
    print(f"URL        : {url}")
    print(f"allowed for generic user-agent (*): {allowed}   crawl-delay: {rp.crawl_delay('*')}")
    if getattr(rp, "disallow_all", False):
        print("NOTE: robots.txt returned 401/403 -> treated as disallow-all")
    if getattr(rp, "allow_all", False):
        print("NOTE: no robots.txt (404) -> allow-all by convention; terms of use still apply")
    today = dt.date.today().isoformat()
    print("\nNow read the terms of use, then log (edit the blanks):")
    print(f"SRCxx,public_web_inspiration,\"<what the page is>\",<you>,manual reading,{today},{today},0,"
          f"<terms summary>,n/a,{'Y-allowed' if allowed else 'Y-DISALLOWED'},{today},<terms URL>,<summary>,N,N,<notes>,planned")


if __name__ == "__main__":
    main(sys.argv)
