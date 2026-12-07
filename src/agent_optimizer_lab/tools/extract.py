"""Extract text from bytes the server already accepted.

Patterns and element rules come from a trusted profile. Model arguments
cannot change them. Extracted text remains untrusted evidence.
"""

import hashlib
import re
from html.parser import HTMLParser

from agent_optimizer_lab.tools.contract import ExtractionProfile, ToolError

_PATTERN_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 ._:[]+*?-"
)
_ACCEPTED_TYPES = ("text/html", "text/plain", "application/xhtml+xml")


def content_type_accepted(value: str) -> bool:
    """Accept a declared type before parameters such as charset."""
    media = value.split(";", 1)[0].strip().lower()
    return media in _ACCEPTED_TYPES


def extract_text(body: bytes, profile: ExtractionProfile, content_type: str) -> str:
    """Return bounded text or raise when the profile is not usable."""
    if not content_type_accepted(content_type):
        raise ToolError("content type is not accepted")
    try:
        decoded = body.decode("utf-8")
    except UnicodeError as exc:
        raise ToolError("body is not utf-8") from exc
    media = content_type.split(";", 1)[0].strip().lower()
    visible = decoded if media == "text/plain" else _visible_text(decoded)
    if profile.mode == "regex":
        text = _regex_extract(visible, profile)
    elif profile.mode == "element":
        if media == "text/plain":
            raise ToolError("element profile does not apply to plain text")
        text = _element_text(decoded, profile)
    else:
        text = visible
    return _collapse(text)


def bounded(text: str, limit: int) -> tuple[str, bool]:
    """Cut extracted text and report whether the cut happened."""
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def sha256_bytes(body: bytes) -> str:
    """Hash the accepted body, not the extracted text."""
    return hashlib.sha256(body).hexdigest()


def _regex_extract(text: str, profile: ExtractionProfile) -> str:
    pattern = profile.pattern or ""
    quantifiers = pattern.count("*") + pattern.count("+") + pattern.count("?")
    if (
        not 1 <= len(pattern) <= 64
        or any(character not in _PATTERN_CHARS for character in pattern)
        or quantifiers > 1
    ):
        raise ToolError("extraction pattern is not trusted")
    match = re.search(pattern, text[:8000])
    if match is None:
        return ""
    return match.group(0)


def _visible_text(html: str) -> str:
    parser = _TextParser()
    parser.feed(html)
    parser.close()
    return parser.text()


def _element_text(html: str, profile: ExtractionProfile) -> str:
    if not profile.tag:
        raise ToolError("element profile is missing a tag")
    parser = _ElementParser(profile.tag, profile.element_id)
    parser.feed(html)
    parser.close()
    return parser.text()


def _collapse(value: str) -> str:
    return " ".join(value.split())


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip:
            self._skip -= 1

    def handle_data(self, data: str) -> None:
        if self._skip == 0:
            self._parts.append(data)

    def text(self) -> str:
        return " ".join(self._parts)


class _ElementParser(HTMLParser):
    def __init__(self, tag: str, element_id: str | None) -> None:
        super().__init__(convert_charrefs=True)
        self._tag = tag.lower()
        self._element_id = element_id
        self._depth = 0
        self._skip = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self._skip += 1
        found = dict(attrs).get("id")
        matched = self._element_id is None or found == self._element_id
        if self._depth == 0 and tag.lower() == self._tag and matched:
            self._depth = 1
            return
        if self._depth:
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self._skip:
            self._skip -= 1
        if self._depth:
            self._depth -= 1

    def handle_data(self, data: str) -> None:
        if self._depth and self._skip == 0:
            self._parts.append(data)

    def text(self) -> str:
        return " ".join(self._parts)
