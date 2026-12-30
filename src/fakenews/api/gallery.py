"""Curated original synthetic demo articles (zero copyrighted benchmark text redistributed)."""

from __future__ import annotations

from typing import TypedDict


class GallerySample(TypedDict):
    id: str
    title: str
    category: str
    expectedLabel: str
    synthetic: bool
    text: str


GALLERY_SAMPLES: tuple[GallerySample, ...] = (
    {
        "id": "real-municipal-budget",
        "title": "Municipal Transit Budget Update",
        "category": "Civic",
        "expectedLabel": "REAL",
        "synthetic": True,
        "text": (
            "The regional transit authority published its quarterly operating statement on "
            "Tuesday, reporting a 2.4 percent increase in off-peak rail ridership compared with "
            "the prior year. According to the finance director, maintenance outlays rose modestly "
            "due to scheduled signal replacements along the northern corridor. Board members will "
            "review the full line-item breakdown at next Thursday's public hearing, and "
            "residents may submit written comments through the agency website until May 15."
        ),
    },
    {
        "id": "real-weather-advisory",
        "title": "Coastal Flood Advisory Briefing",
        "category": "Science",
        "expectedLabel": "REAL",
        "synthetic": True,
        "text": (
            "Meteorologists issued a minor coastal flood advisory for low-lying harbors ahead "
            "of Thursday evening's high tide. Forecast models indicate peak water levels roughly "
            "one foot above normal as onshore winds persist overnight. Emergency management "
            "officials advised drivers to avoid standing water near shoreline roads and noted "
            "that ferry schedules may see brief delays during the morning commute."
        ),
    },
    {
        "id": "real-grid-storage",
        "title": "Regional Battery Storage Milestone",
        "category": "Energy",
        "expectedLabel": "REAL",
        "synthetic": True,
        "text": (
            "Utility engineers completed commissioning tests on a 120-megawatt lithium-iron-"
            "phosphate battery facility outside Harborview this week. The installation stores "
            "surplus midday solar generation and dispatches power during late-afternoon demand "
            "peaks. Independent grid monitors said the project passed required voltage stability "
            "checks and is expected to enter routine commercial dispatch next month, pending "
            "final filing with state regulators."
        ),
    },
    {
        "id": "fake-secret-tariff-rewrite",
        "title": "Secret Overnight Currency Decree",
        "category": "Finance",
        "expectedLabel": "FAKE",
        "synthetic": True,
        "text": (
            "SHOCKING BREAKING: Unverified insiders reveal that an unnamed midnight committee "
            "secretly signed an emergency decree freezing every household checking account "
            "before sunrise! Mainstream reporters refuse to cover the hidden directive, which "
            "allegedly bans withdrawals over fifty dollars until citizens purchase a special "
            "digital voucher. Share this urgent warning everywhere before the post disappears "
            "and wake up before the bankers lock everyone out forever!"
        ),
    },
    {
        "id": "fake-miracle-tonic",
        "title": "Hidden Kitchen Spice Cure Exposed",
        "category": "Health",
        "expectedLabel": "FAKE",
        "synthetic": True,
        "text": (
            "BOMBSHELL discovery silenced by major hospitals! Anonymous lab workers claim a "
            "single tablespoon of boiled salt water mixed with crushed lemon seeds completely "
            "erases chronic heart disease in forty-eight hours. Pharmaceutical executives "
            "reportedly buried the miraculous trial results and threatened doctors who spoke "
            "out about the free pantry cure. Forward this message to family right now before "
            "censors pull the shocking confession offline!"
        ),
    },
    {
        "id": "fake-neutral-style-attack",
        "title": "Formal-Tone Fabricated Satellite Story",
        "category": "Style Attack",
        "expectedLabel": "FAKE",
        "synthetic": True,
        "text": (
            "In a brief memorandum circulated without institutional seal or verifiable author, "
            "unidentified analysts asserted that international aviation regulators have quietly "
            "ordered commercial airliners to switch off all GPS transponders across northern "
            "ocean routes beginning next Monday due to an undisclosed orbital artifact. Neither "
            "the aviation agency nor any major carrier has published a notice confirming the "
            "claimed directive, and no supporting flight advisory identifier was provided."
        ),
    },
)

GALLERY_BY_ID: dict[str, GallerySample] = {s["id"]: s for s in GALLERY_SAMPLES}
