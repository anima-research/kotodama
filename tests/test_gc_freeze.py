"""train.freeze_long_lived_objects: after it, the objects alive move to the permanent generation, and a full
collection no longer visits them."""

from __future__ import annotations

import gc

from kotodama.training.train import freeze_long_lived_objects


def test_freeze_moves_live_objects_out_of_collection():
    keep = [{"i": i} for i in range(5000)]  # long-lived objects, as a model and its graphs are
    try:
        n = freeze_long_lived_objects()
        assert n >= len(keep) and gc.get_freeze_count() == n
        tracked = {id(o) for o in gc.get_objects()}
        assert not any(id(d) in tracked for d in keep[:100])  # frozen objects are out of the generations
    finally:
        gc.unfreeze()
