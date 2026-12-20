"""Loads the help pages and cuts them into sections."""

import re
from dataclasses import dataclass
from importlib.resources import files


@dataclass(frozen=True)
class Section:
    id: str  # "late-payments#late-fee": also what an answer cites
    title: str  # "Late payments: Late fee"
    text: str


def slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")


def load_sections() -> list[Section]:
    """One section per "## " heading.

    Cutting at headings keeps each answer in one piece. Cutting every N
    characters would split sentences and make a citation point at nothing.
    """
    sections = []
    for page in sorted(files("support_agent").joinpath("help").iterdir(), key=lambda p: p.name):
        head, *parts = page.read_text(encoding="utf-8").split("\n## ")
        page_title = head.removeprefix("# ").strip()
        for part in parts:
            heading, _, body = part.partition("\n")
            sections.append(
                Section(
                    id=f"{page.name.removesuffix('.md')}#{slug(heading)}",
                    title=f"{page_title}: {heading.strip()}",
                    text=" ".join(body.split()),
                )
            )
    return sections
