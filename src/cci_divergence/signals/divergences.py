"""Regular and hidden divergence classification."""


DIVERGENCE_TYPES = (
    "regular_bullish",
    "regular_bearish",
    "hidden_bullish",
    "hidden_bearish",
    "early_directional",
)


def detect_divergences(*args, **kwargs):
    raise NotImplementedError("Implement 2-, 3- and 4+-pivot divergence variants")
