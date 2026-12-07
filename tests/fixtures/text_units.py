"""
A unit's closing, read from markup (the WebUI skill's §2 text roles; BACKLOG 99, LR2a).
=======================================================================================
A unit (``shep-unit``, ``shep-fact``) is an inline block, and a browser may break between an
inline block's end and the text right after it, a comma or a stop included (UAX #14 forbids
that break in plain text). `led_after_unit` lists each closing mark (`renderers.CLOSE_MARKS`)
that markup places right after a unit's end, before any other text: a line could start with
it. Inline spans inside a unit (a name's pieces, a date's ``nowrap`` pieces) are not units, so
a mark after them but inside the unit is not listed. `words_of` reads a block's words with no
gap inside a word drawn in pieces.

Module: tests/fixtures/text_units.py
"""
from __future__ import annotations

from html.parser import HTMLParser
from typing import List

from src.webui.components.renderers import CLOSE_MARKS

#: The classes of an inline block that a line may break after.
UNIT_CLASSES = frozenset({"shep-unit", "shep-fact"})
_VOID = frozenset({"area", "br", "hr", "img", "input", "wbr"})


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.open: List[bool] = []
        self.after_unit = False
        self.found: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag not in _VOID:
            classes = set((dict(attrs).get("class") or "").split())
            self.open.append(bool(classes & UNIT_CLASSES))

    def handle_endtag(self, tag):
        if tag not in _VOID and self.open:
            # A unit's end, or any end tag after it before more text: the next text follows it.
            self.after_unit = self.open.pop() or self.after_unit

    def handle_data(self, data):
        if self.after_unit and data[:1] and data[0] in CLOSE_MARKS:
            self.found.append(data[:12])
        if data:
            self.after_unit = False


#: The inline pieces of one word: a name's or a token's pieces (``shep-brk`` and its spans, a
#: hyphen glued to the character after it, ``shep-nowrap``), a unit round them and the code that
#: draws a token. A tag of these is no gap between words; any other tag is.
_PIECE_CLASSES = frozenset({"", "shep-brk", "shep-nowrap", "shep-unit", "shep-tok", "shep-ident"})


class _Words(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.open: List[bool] = []
        self.out: List[str] = []

    def _piece(self, tag: str, attrs) -> bool:
        classes = set((dict(attrs).get("class") or "").split()) or {""}
        return tag in ("span", "code") and classes <= _PIECE_CLASSES

    def handle_starttag(self, tag, attrs):
        if tag == "wbr":
            return
        piece = self._piece(tag, attrs)
        if tag not in _VOID:
            self.open.append(piece)
        if not piece:
            self.out.append(" ")

    def handle_endtag(self, tag):
        if tag in _VOID or not self.open:
            return
        if not self.open.pop():
            self.out.append(" ")

    def handle_data(self, data):
        self.out.append(data)


def words_of(html: str) -> str:
    """What a reader sees of a block, a tag a space, every run of white space one space, except
    the pieces of a name, a token or a unit (no gap inside a word: "Fine-tune", "model-03.pt",
    never "Fine -t une")."""
    reader = _Words()
    reader.feed(html)
    reader.close()
    return " ".join("".join(reader.out).split())


def led_after_unit(html: str) -> List[str]:
    """The text after each unit's end that starts with a closing mark, in order."""
    reader = _Reader()
    reader.feed(html)
    reader.close()
    return reader.found


__all__ = ["UNIT_CLASSES", "led_after_unit", "words_of"]
