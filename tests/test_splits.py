import pytest

from data.splits import family, load_splits, partition, use_for_tuning

SINTEL = ["alley_1", "alley_2", "ambush_2", "ambush_4", "ambush_5", "ambush_6", "ambush_7", "bamboo_1",
          "bamboo_2", "bandage_1", "bandage_2", "cave_2", "cave_4", "market_2", "market_5", "market_6",
          "mountain_1", "shaman_2", "shaman_3", "sleeping_1", "sleeping_2", "temple_2", "temple_3"]


def test_every_sintel_scene_listed_and_families_not_split():
    cfg = load_splits()
    listed = set(cfg["sintel"]["train"]) | set(cfg["sintel"]["heldout"])
    assert listed == set(SINTEL)
    by_family = {}
    for s in SINTEL:
        by_family.setdefault(family("sintel", s), set()).add(partition("sintel", s))
    assert all(len(p) == 1 for p in by_family.values()), by_family


def test_tum_all_listed():
    from data.tum import SCENES
    assert {partition("tum", s) for s in SCENES} == {"train", "heldout"}
    cfg = load_splits()
    assert set(cfg["tum"]["train"]) | set(cfg["tum"]["heldout"]) == set(SCENES)


def test_hash_rule_is_stable_and_roughly_balanced():
    names = [f"scene{i}" for i in range(400)]
    a = [partition("realx3d", n) for n in names]
    assert a == [partition("realx3d", n) for n in names]
    assert 0.2 < a.count("heldout") / len(a) < 0.4


def test_unseen_degradations_excluded_from_tuning():
    s = next(n for n in (f"scene{i}" for i in range(100)) if partition("realx3d", n) == "train")
    assert use_for_tuning("realx3d", s, condition="lowlight")
    assert not use_for_tuning("realx3d", s, condition="smoke")
    assert not use_for_tuning("realx3d", s, condition="lowlight", synthetic="haze")
    assert not use_for_tuning("sintel", "cave_2")


def test_overlap_rejected(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text("sintel:\n  train: [a]\n  heldout: [a]\n")
    with pytest.raises(ValueError):
        load_splits(str(p))
