"""The result panel of the app, as HTML. Its look is in app/style.css."""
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

def _links(species: Species) -> str:
    links = []
    if species.inat_id is not None:
        links.append((f"https://www.inaturalist.org/taxa/{species.inat_id}", "iNaturalist"))
    genus, _, epithet = species.name.partition(" ")
    query = urlencode({"genus": genus, "species": epithet})
    links.append((f"https://reptile-database.reptarium.cz/species?{query}", "Reptile Database"))
    return " · ".join(f'<a href="{escape(url)}" target="_blank" rel="noopener">{label}</a>' for url, label in links)


def _row(species: Species, probability: float, best: bool) -> str:
    title = f"<em>{escape(species.name)}</em>"
    if species.common_name:
        title = f'<strong class="common">{escape(species.common_name)}</strong> {title}'
    tag = '<span class="venom-tag">venomous</span>' if species.venomous else ""
    details = [escape(species.family or "family unknown")]
    if species.other_names:
        details.append(f"also listed as {escape(', '.join(species.other_names))}")
    width = max(1.0, 100 * probability)
    return (
        f'<div class="match{" best" if best else ""}">'
        f'<div class="name"><span>{title}{tag}</span><span class="share">{probability:.0%}</span></div>'
        f'<div class="meter"><i style="width:{width:.1f}%"></i></div>'
        f'<div class="about">{" · ".join(details)} · {_links(species)}</div>'
        "</div>"
    )


def _footer() -> str:
    return f'<div class="note"><p><strong>{DISCLAIMER}</strong></p><p>{LIMITS}</p></div>'


def message_html(text: str) -> str:
    return f'<div class="panel">{escape(text)}</div>{_footer()}'


def loading_html() -> str:
    return f'<div class="panel" role="status"><div class="slither">{"<i></i>" * 7}</div>Looking at your snake…</div>{_footer()}'


def result_html(prediction: Prediction, table: ClassTable) -> str:
    if prediction.warn:
        banner = '<div role="alert" class="verdict warn"><p><strong>Possibly venomous — keep away</strong></p></div>'
    else:
        banner = (
            '<div class="verdict calm"><p>No venom warning. '
            "This does not mean the snake is harmless: keep your distance.</p></div>"
        )
    heading = "Not sure — the closest candidates are:" if prediction.unsure else "Closest matches:"
    rows = "".join(
        _row(table.species[index], probability, rank == 0) for rank, (index, probability) in enumerate(prediction.top)
    )
    return f"{banner}<p><strong>{heading}</strong></p>{rows}{_footer()}"
