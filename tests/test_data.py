from xgmon.data import (FEATURES, load_shots, match_batches, reference_and_serving,
                        split_by_match)


def test_dataset_has_both_tournaments():
    wc, euro = reference_and_serving(load_shots())
    assert len(wc) == 1430 and len(euro) == 1304
    assert set(FEATURES) <= set(wc.columns)


def test_split_by_match_never_shares_a_match():
    wc, _ = reference_and_serving(load_shots())
    a, b = split_by_match(wc, frac=0.2)
    assert set(a.match_id).isdisjoint(set(b.match_id))
    assert len(a) + len(b) == len(wc)
    assert abs(b.match_id.nunique() / wc.match_id.nunique() - 0.2) < 0.02


def test_split_is_reproducible():
    wc, _ = reference_and_serving(load_shots())
    assert split_by_match(wc, 0.2)[1].match_id.unique().tolist() == \
        split_by_match(wc, 0.2)[1].match_id.unique().tolist()


def test_match_batches_cover_every_shot_in_kickoff_order():
    _, euro = reference_and_serving(load_shots())
    batches = list(match_batches(euro, 3))
    assert sum(len(b) for _, b in batches) == len(euro)
    firsts = [ids[0] for ids, _ in batches]
    assert firsts == sorted(firsts)
    assert len(batches) == 17
