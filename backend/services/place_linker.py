"""Turns the places found in a transcribed page into rows the country map can show.

The pipeline gives every place mention a list of possible official places
(`official_place_candidates`). Here each mention goes through the same
resolver the project already has (place_lookup -> candidates -> country_codes):

  resolved       one place, with coordinates and a country  -> shown on the map
  no_country     one place, but no country code             -> kept for review
  ambiguous      several different places fit               -> kept for review
  no_candidates  nothing usable                             -> kept for review

Only "resolved" mentions go to the map. The rest stay in page_lines.places with
all their candidates, so a person can decide later. Nothing is guessed.
"""

import logging
import re
from functools import lru_cache
from pathlib import Path

import config
from database.repository import Repository
from services.candidates import choose_candidate
from services.place_lookup import PlaceLookup

logger = logging.getLogger("uvicorn.error")

SNIPPET_CHARS = 200
CLOSING_LINES = 8
WORD = r"[^\W\d_]+(?:[-’'][^\W\d_]+)*"
MONTH = (
    r"jan(?:uarii?|uar)|feb(?:ruarii?|ruar)|m(?:artii?|ärz|erz|artz)|"
    r"apr(?:ilis?)?|ma(?:ii?|ij)|iun(?:ii?|i)|jun(?:ii?|i)|iul(?:ii?|i)|"
    r"jul(?:ii?|i)|aug(?:usti?|ust)|sep(?:tembris?|tember|t)?|"
    r"o(?:ctobris?|ctober|ktober)|nov(?:embris?|ember)?|"
    r"de[cz](?:embris?|ember)?"
)
CLOSING_DATELINE = re.compile(
    rf"^\s*(?:(?:ex|ab?|in|zu|aus|von)\s+)?"
    rf"(?P<place>{WORD}(?: +{WORD}){{0,2}})"
    rf"(?:\s*[,;:]\s*|\s+)(?:(?:den|die)\s+)?"
    rf"(?:[1-9]|[12][0-9]|3[01])\.?\s+(?:{MONTH})\.?\s+"
    rf"(?:anno\s+)?[12][0-9]{{3}}[.?!]?\s*$",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def get_lookup() -> PlaceLookup:
    """The official place list, loaded once."""
    resources = Path(config.BASE_DIR) / "resources"
    return PlaceLookup.from_files(resources / "place_variants.json", resources / "localities.xml")


def add_missing_page_candidates(lines: list[dict], lookup: PlaceLookup | None = None) -> list[dict]:
    """Expose resolved variants on old transcriptions without modifying saved rows."""
    if not any(line.get("places") for line in lines):
        return lines
    lookup = lookup or get_lookup()

    def add_candidate(mention: dict) -> dict:
        if mention.get("official_place_candidates"):
            return mention
        candidates = lookup.candidates_for(mention["text"])
        choice = choose_candidate(candidates)
        if choice.status != "resolved":
            return mention
        return {
            **mention,
            "official_place_candidates": [
                c for c in candidates if c["official_place_id"] == choice.official_place_id
            ],
            "place_link_status": "candidate_for_review",
            "sources": list(
                dict.fromkeys([*(mention.get("sources") or []), "official_source_variant"])
            ),
        }

    return [
        {**line, "places": [add_candidate(m) for m in line.get("places") or []]} for line in lines
    ]


def is_last_page(repo: Repository, page: dict) -> bool:
    pages = repo.list_pages(page["document_id"])
    return bool(pages and pages[-1]["id"] == page["id"])


def _closing_line_indices(lines: list[dict]) -> list[int]:
    # Old saved lines have no region, and annotations can be appended after
    # the body. Use the page geometry to recover physical reading order.
    body = [i for i, line in enumerate(lines) if line.get("region") != "left_marginalia"]
    if body and all(lines[i].get("bbox") for i in body):
        body.sort(key=lambda i: lines[i]["bbox"][1])
    return body[-CLOSING_LINES:]


def add_closing_place_mentions(lines: list[dict], lookup: PlaceLookup) -> list[dict]:
    """Propose exact historical aliases in a closing place–date formula."""
    result = list(lines)
    for i in _closing_line_indices(lines):
        line = lines[i]
        match = CLOSING_DATELINE.fullmatch(line["text"])
        if not match:
            continue
        surface = match["place"]
        start, end = match.span("place")
        places = line.get("places") or []
        if any(m["start"] < end and start < m["end"] for m in places):
            continue
        candidates = lookup.candidates_for(surface)
        if not candidates:
            continue
        mention = {
            "start": start,
            "end": end,
            "text": surface,
            "sources": ["closing_dateline", "official_source_variant"],
            "official_place_candidates": candidates,
            "place_link_status": "candidate_for_review" if len(candidates) == 1 else "ambiguous",
        }
        result[i] = {**line, "places": sorted([*places, mention], key=lambda m: m["start"])}
    return result


def _unique_pin(mention: dict, lookup: PlaceLookup) -> dict | None:
    candidates = [
        *(mention.get("official_place_candidates") or []),
        *lookup.candidates_for(mention["text"]),
    ]
    # An alternative without coordinates is still an alternative. Distinct
    # official identities must not collapse simply because they are nearby.
    ids = {c.get("official_place_id") for c in candidates if c.get("official_place_id")}
    unknown_unlocated = any(
        not c.get("official_place_id") and (c.get("latitude") is None or c.get("longitude") is None)
        for c in candidates
    )
    if len(ids) != 1 or unknown_unlocated:
        return None
    choice = choose_candidate(candidates)
    if choice.status not in {"resolved", "no_country"} or not choice.official_place_id:
        return None
    return {
        "official_place_id": choice.official_place_id,
        "name": choice.name,
        "country_code": choice.country_code,
        "latitude": choice.latitude,
        "longitude": choice.longitude,
    }


def page_places_for_display(
    lines: list[dict], *, last_page: bool, lookup: PlaceLookup | None = None
) -> list[dict]:
    if not lines or (not last_page and not any(line.get("places") for line in lines)):
        return lines
    lookup = lookup or get_lookup()
    if last_page:
        lines = add_closing_place_mentions(lines, lookup)
    lines = add_missing_page_candidates(lines, lookup)
    return [
        {
            **line,
            "places": [
                {**m, "map_location": _unique_pin(m, lookup)} for m in line.get("places") or []
            ],
        }
        for line in lines
    ]


def resolve_page(lines: list[dict], lookup: PlaceLookup) -> list[dict]:
    """One dict per resolved mention, ready for repo.replace_page_mentions."""
    found = []
    for line in lines:
        text = (line.get("text") or "").strip()
        for mention in line.get("places") or []:
            pin = _unique_pin(mention, lookup)
            if pin and pin["country_code"]:
                found.append(
                    {
                        "official_place_id": pin["official_place_id"],
                        "name": pin["name"],
                        "country_code": pin["country_code"],
                        "lat": pin["latitude"],
                        "lng": pin["longitude"],
                        "snippet": text[:SNIPPET_CHARS],
                    }
                )
    return found


def store_page_places(repo: Repository, page_id: str, lines: list[dict]) -> int:
    """Replace the map entries of one page. Returns how many mentions were stored.

    Never raises: the transcription is already saved, and a problem with the map
    must not turn a finished page into a failed one.
    """
    try:
        lookup = get_lookup()
        page = repo.get_page(page_id)
        if page and is_last_page(repo, page):
            lines = add_closing_place_mentions(lines, lookup)
        mentions = resolve_page(lines, lookup)
        repo.replace_page_mentions(page_id, mentions)
        return len(mentions)
    except Exception:
        logger.exception("Could not store the places of page %s", page_id)
        return 0
