from importlib.metadata import entry_points

import ezmsg.core as ez
import pytest


def test_component_registrations_load_distinct_units():
    """Every ezmsg.components registration imports a Unit or Collection, and no two share a short name (#30)."""
    eps = [ep for ep in entry_points(group="ezmsg.components") if ep.value.startswith("ezmsg.learn.")]
    assert eps, "ezmsg-learn registers no components; is the package installed?"
    classes = [ep.load() for ep in eps]
    assert all(issubclass(cls, (ez.Unit, ez.Collection)) for cls in classes)
    short_names = [ep.name.rsplit(".", 1)[-1] for ep in eps]
    assert len(short_names) == len(set(short_names))


def test_old_linear_regressor_unit_name_is_a_deprecated_alias():
    """#30: the refitting Unit shared the incremental one's name; the old name still imports, with a warning."""
    from ezmsg.learn.process import linear_regressor
    from ezmsg.learn.process.adaptive_linear_regressor import AdaptiveLinearRegressorUnit

    with pytest.warns(DeprecationWarning, match="renamed LinearRegressorUnit"):
        alias = linear_regressor.AdaptiveLinearRegressorUnit
    assert alias is linear_regressor.LinearRegressorUnit
    assert alias is not AdaptiveLinearRegressorUnit
