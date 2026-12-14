"""The social-share (Open Graph) card: image exists at 1200x630 and index.html advertises it."""

from __future__ import annotations

import struct
from pathlib import Path

WEB_DIR = Path(__file__).resolve().parents[1] / "src" / "rag" / "web"
OG_IMAGE_URL = "https://rag.ai-assisted.dev/static/og.png"


def test_og_image_is_a_1200x630_png() -> None:
    png = (WEB_DIR / "og.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", png[16:24])  # IHDR width/height
    assert (width, height) == (1200, 630)
    # The editable master the PNG is rendered from stays in the repo.
    assert (WEB_DIR / "og.svg").exists()


def test_index_advertises_the_og_image() -> None:
    html = (WEB_DIR / "index.html").read_text()
    assert f'property="og:image" content="{OG_IMAGE_URL}"' in html
    assert f'name="twitter:image" content="{OG_IMAGE_URL}"' in html
    assert 'property="og:image:width" content="1200"' in html
    assert 'property="og:image:height" content="630"' in html
    assert 'name="twitter:card" content="summary_large_image"' in html
    assert 'property="og:title"' in html
    assert 'property="og:description"' in html
