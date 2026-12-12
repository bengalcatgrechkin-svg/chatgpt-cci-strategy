from cci_divergence.signals.entry_catalog import ENTRY_VARIANTS, FILTER_FAMILIES


def test_eight_distinct_entry_variants_are_registered():
    assert len(ENTRY_VARIANTS) == 8
    assert len({item.key for item in ENTRY_VARIANTS}) == 8
    assert len({item.trigger for item in ENTRY_VARIANTS}) == 8


def test_filters_are_not_mislabeled_as_entry_triggers():
    assert "trend" in FILTER_FAMILIES
    assert "impulse_strength" in FILTER_FAMILIES
    assert all(item.trigger not in FILTER_FAMILIES for item in ENTRY_VARIANTS)
