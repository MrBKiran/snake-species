"""The result panel of the app, as HTML. Colours come from Gradio's theme variables, so dark mode works."""
from __future__ import annotations

from html import escape
from urllib.parse import urlencode

from snakeid.labels import ClassTable, Species
from snakeid.predictor import Prediction

DISCLAIMER = "Not a medical tool. After any snakebite, get emergency care whatever this app says."
LIMITS = (
    "This first version always names a snake, even for a photo without one. The percentages are not calibrated: "
    "read them as a ranking, not as the chance of being right."
)

_BOX = "padding:12px 16px;border-radius:8px;margin-bottom:12px;"
_MUTED = "color:var(--body-text-color-subdued);font-size:0.9em;"
_BADGE = "background:#b91c1c;color:#fff;border-radius:4px;padding:1px 6px;font-size:0.8em;margin-left:6px;"


def _links(species: Species) -> str:
    links = []
    if species.inat_id is not None:
        links.append((f"https://www.inaturalist.org/taxa/{species.inat_id}", "iNaturalist"))
    genus, _, epithet = species.name.partition(" ")
    query = urlencode({"genus": genus, "species": epithet})
    links.append((f"https://reptile-database.reptarium.cz/species?{query}", "Reptile Database"))
    return " · ".join(f'<a href="{escape(url)}" target="_blank" rel="noopener">{label}</a>' for url, label in links)


def _row(species: Species, probability: float) -> str:
    title = f"<em>{escape(species.name)}</em>"
    if species.common_name:
        title = f"<strong>{escape(species.common_name)}</strong> · {title}"
    badge = f'<span style="{_BADGE}">venomous</span>' if species.venomous else ""
    details = [escape(species.family or "family unknown")]
    if species.other_names:
        details.append(f"also listed as {escape(', '.join(species.other_names))}")
    width = max(1.0, 100 * probability)
    return (
        '<div style="margin-bottom:14px;">'
        f"<div>{title}{badge}</div>"
        '<div style="display:flex;align-items:center;gap:8px;margin:4px 0;">'
        '<div style="flex:1;background:var(--neutral-200);border-radius:4px;height:8px;">'
        f'<div style="width:{width:.1f}%;background:var(--primary-500);border-radius:4px;height:8px;"></div></div>'
        f'<span style="min-width:3.5em;text-align:right;">{probability:.0%}</span></div>'
        f'<div style="{_MUTED}">{" · ".join(details)} · {_links(species)}</div>'
        "</div>"
    )


def _footer() -> str:
    return f'<div style="{_MUTED}"><p><strong>{DISCLAIMER}</strong></p><p>{LIMITS}</p></div>'


def message_html(text: str) -> str:
    return f'<div style="{_BOX}border:1px solid var(--border-color-primary);">{escape(text)}</div>{_footer()}'


def result_html(prediction: Prediction, table: ClassTable) -> str:
    if prediction.warn:
        banner = (
            f'<div role="alert" style="{_BOX}background:#b91c1c;color:#fff;">'
            '<strong style="font-size:1.2em;">Possibly venomous — keep away</strong></div>'
        )
    else:
        banner = (
            f'<div style="{_BOX}border:1px solid var(--border-color-primary);">No venom warning. '
            "This does not mean the snake is harmless: keep your distance.</div>"
        )
    heading = "Not sure — the closest candidates are:" if prediction.unsure else "Closest matches:"
    rows = "".join(_row(table.species[index], probability) for index, probability in prediction.top)
    return f"{banner}<p><strong>{heading}</strong></p>{rows}{_footer()}"
