from cci_divergence.signals.strategy_matrix import build_initial_matrix


def test_initial_matrix_has_96_unique_signal_entry_variants():
    matrix = build_initial_matrix()
    assert len(matrix) == 4 * 3 * 8 == 96
    assert len({item.strategy_id for item in matrix}) == 96


def test_matrix_covers_each_divergence_pivot_count_and_entry():
    matrix = build_initial_matrix()
    assert {item.divergence_type for item in matrix} == {
        "regular_bullish", "regular_bearish", "hidden_bullish", "hidden_bearish"
    }
    assert {item.pivot_count for item in matrix} == {2, 3, 4}
    assert {item.entry_key for item in matrix} == {f"E{i}" for i in range(1, 9)}
