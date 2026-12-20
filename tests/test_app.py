from snakeid.predictor import Prediction
from snakeid.render import DISCLAIMER, message_html, result_html
from test_predictor import _table


def _result(warn=False, unsure=False, top=((1, 0.7), (0, 0.2))):
    return Prediction(top=list(top), p_venomous=0.9 if warn else 0.05, warn=warn, unsure=unsure)


def test_venomous_result_shows_the_warning_first():
    page = result_html(_result(warn=True, top=((0, 0.9),)), _table())
    assert "Possibly venomous" in page and page.index("Possibly venomous") < page.index("Naja naja")
    assert "Spectacled Cobra" in page and "Elapidae" in page and DISCLAIMER in page


def test_no_warning_never_claims_the_snake_is_safe():
    page = result_html(_result(), _table())
    assert "Possibly venomous" not in page
    assert "does not mean the snake is harmless" in page
    assert "also listed as Chionactis annulata" in page
    assert "https://www.inaturalist.org/taxa/2" in page and "genus=Sonora&species=annulata" in page.replace("&amp;", "&")


def test_unsure_results_say_so():
    assert "Not sure" in result_html(_result(unsure=True), _table())
    assert "Not sure" not in result_html(_result(), _table())


def test_text_is_escaped():
    assert "&lt;img&gt;" in message_html("<img>") and "<img>" not in message_html("<img>")
