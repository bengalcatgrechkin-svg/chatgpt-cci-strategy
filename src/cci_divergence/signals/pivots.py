"""Confirmed pivot detection.

Important: a pivot at candle i must not be emitted until its right-side
confirmation candles have closed. The emitted event must carry both pivot time
and confirmation time.
"""


def find_confirmed_pivots(*args, **kwargs):
    raise NotImplementedError("Define pivot rules and implement confirmation-safe detection")
