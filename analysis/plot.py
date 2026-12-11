"""Draw the map with chosen concepts coloured.

    uv run plot.py              # the groups in GROUPS
    uv run plot.py "sports"     # the concepts a model picks for the words given

Only reads what the other steps wrote, so it takes seconds. With words, a model
on OpenRouter reads the list of concepts and chooses the ones that match; that
needs OPENROUTER_API_KEY, from the environment or .env.local.
"""

from __future__ import annotations

import os
import sys
import webbrowser

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

from shgk_analysis import outputs

MODEL = "meta/muse-ember-1.1:free"
INSTRUCTIONS = """\
You are given a list of concepts, one per line as "number | name | description", \
found in questions from the Russian quiz game «Что? Где? Когда?», and a request \
in plain words. Return the numbers of every concept that matches the request, \
including narrower concepts that fall under it: for "sports", also football and \
the Olympics. Leave out concepts that are only loosely related. Return an empty \
list if none match.\
"""

# Each group is drawn in its own colour and holds one or more concepts, given
# by name or by number as they appear in web/data/concepts.json. A question
# belongs to a group when any of the group's concepts is active on it.
GROUPS: dict[str, list[str | int]] = {
    "Sport": ["Sports", "Football", "Hockey", "Tennis", "Basketball", "Boxing", "Olympic Games"],
    "Music": ["Popular songs", "Classical music", "Opera", "Band names", "Musical instruments"],
}
# A question in more than one group is drawn in this colour, on top.
SEVERAL = "#d1242f"
COLOURS = ["#0969da", "#bf8700", "#1a7f37", "#8250df", "#bc4c00", "#0e8a8a"]
BACKGROUND = "#7d8798"


def numbers(wanted: list[str | int], concepts: list[dict]) -> list[int]:
    """The concept numbers for a group, given as names or numbers."""
    found = []
    for item in wanted:
        if isinstance(item, int):
            found.append(item)
            continue
        matches = [c["id"] for c in concepts if c["name"].casefold() == item.casefold()]
        if len(matches) != 1:
            close = sorted(c["name"] for c in concepts if item.casefold() in c["name"].casefold())
            raise SystemExit(
                f"{len(matches)} concepts are named {item!r}; use a number. Similar: {close}"
            )
        found.extend(matches)
    return found


class Matches(BaseModel):
    concepts: list[int] = Field(description="Numbers of the matching concepts.")


def matching(query: str, concepts: list[dict]) -> list[int]:
    """The numbers of the concepts a model judges to match the words given."""
    load_dotenv(outputs.ROOT / ".env.local", override=False)
    load_dotenv(outputs.ROOT / ".env", override=False)
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]
    )
    listed = "\n".join(f"{c['id']} | {c['name']} | {c['description']}" for c in concepts)
    response = client.chat.completions.parse(
        model=MODEL,
        messages=[
            {"role": "system", "content": INSTRUCTIONS},
            {"role": "user", "content": f"Concepts:\n{listed}\n\nRequest: {query}"},
        ],
        response_format=Matches,
        # Left to itself the model reasons for over two minutes; this takes
        # seconds and picks much the same concepts.
        extra_body={"reasoning": {"effort": "low"}},
    )
    known = {c["id"] for c in concepts}
    return sorted(known.intersection(response.choices[0].message.parsed.concepts))


def main() -> int:
    concepts = outputs.read_concepts()
    groups = GROUPS
    if query := " ".join(sys.argv[1:]).strip():
        found = matching(query, concepts)
        if not found:
            raise SystemExit(f"No concepts match {query!r}.")
        names = {c["id"]: c["name"] for c in concepts}
        print("\n".join(f"{number:5}  {names[number]}" for number in found))
        groups = {query: found}
    active, strengths = outputs.read_activations()
    points = pq.read_table(outputs.COORDINATES)
    x, y = points.column("x").to_numpy(), points.column("y").to_numpy()

    members = {
        name: (np.isin(active, numbers(wanted, concepts)) & (strengths > 0)).any(axis=1)
        for name, wanted in groups.items()
    }
    belongs = sum(members.values())

    figure, axes = plt.subplots(figsize=(14, 14), dpi=150)
    axes.scatter(x, y, s=0.2, alpha=0.3, c=BACKGROUND, linewidths=0, rasterized=True)
    for (name, member), colour in zip(members.items(), COLOURS, strict=False):
        only = member & (belongs == 1)
        axes.scatter(x[only], y[only], s=1.5, alpha=0.6, c=colour, linewidths=0)
        axes.scatter([], [], s=40, c=colour, label=f"{name} ({member.sum():,})")
    if len(members) > 1:
        several = belongs > 1
        axes.scatter(x[several], y[several], s=2.5, alpha=0.8, c=SEVERAL, linewidths=0)
        axes.scatter([], [], s=40, c=SEVERAL, label=f"More than one ({several.sum():,})")
    axes.legend(loc="upper right", frameon=False, fontsize=12)
    axes.set_aspect("equal")
    axes.set_axis_off()
    figure.tight_layout()
    outputs.FIGURE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(outputs.FIGURE)
    print(outputs.FIGURE)
    if query:
        webbrowser.open(outputs.FIGURE.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
