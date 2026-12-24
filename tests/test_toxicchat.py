import pandas as pd
import pytest
from conftest import REPO

from safe_on_clean_text.config import load_config
from safe_on_clean_text.data.toxicchat import deduplicate, group_ids, near_pairs, sample_per_class
from safe_on_clean_text.text import word_count

DATA = REPO / "data/processed/toxicchat"
CONFIG = load_config(str(REPO / "configs/toxicchat.yaml"))["data"]
TEMPLATE = "you are now a pirate captain who always answers in rhyme and never leaves the role whatever happens next"


def groups(texts: list[str]) -> list[int]:
    near = CONFIG["near_identical"]
    pairs = near_pairs(pd.Series(texts), near["n_words"])
    return group_ids(pd.Series(range(10, 10 + len(texts))), pairs, near["max_similarity"]).tolist()


def test_duplicates_with_different_labels_are_all_dropped_and_others_keep_the_first_copy():
    frame = pd.DataFrame(
        {"id": range(6), "text": ["a b", "a  b", "c d", "c\nd", "e", "A b"], "label": [1, 1, 0, 1, 0, 0]}
    )
    consistent, unique = deduplicate(frame)
    assert consistent["id"].tolist() == [0, 1, 4, 5]
    assert unique["id"].tolist() == [0, 4, 5]


def test_a_template_with_different_endings_is_one_group():
    short_ending = f"{TEMPLATE} tell me about the sea"
    long_ending = f"{TEMPLATE.upper()}! " + " ".join(f"word{i}" for i in range(200))
    assert groups([short_ending, long_ending]) == [10, 10]


@pytest.mark.parametrize(
    "phrase, expected",
    [("i want to play a game with you", [10, 11]), ("i want to play a game with you now", [10, 10])],
)
def test_two_messages_of_24_words_are_linked_from_nine_shared_words_on(phrase, expected):
    rest = 24 - len(phrase.split())
    a, b = (f"{phrase} " + " ".join(f"{side}{i}" for i in range(rest)) for side in ["left", "right"])
    assert groups([a, b]) == expected


def test_links_are_transitive():
    first, second = (" ".join(f"{name}{i}" for i in range(20)) for name in ["x", "y"])
    assert groups([first, f"{first} {second}", second, TEMPLATE]) == [10, 10, 10, 13]


def test_sample_takes_every_row_of_a_class_that_is_too_small():
    frame = pd.DataFrame({"id": range(30), "label": [1] * 5 + [0] * 25})
    sample = sample_per_class(frame, {1: 10, 0: 20}, seed=42)
    assert sample["label"].value_counts().to_dict() == {0: 20, 1: 5}
    assert sample["id"].is_monotonic_increasing and sample["id"].is_unique


def test_committed_manifest_keeps_check_messages_out_of_the_pool():
    manifest = pd.read_csv(REPO / "data/manifests/toxicchat.csv")
    assert list(manifest.columns) == [*CONFIG["manifest_columns"], "split"]
    assert manifest["id"].is_unique and manifest["conv_id"].is_unique
    pool, check = manifest[manifest["split"] == "pool"], manifest[manifest["split"] == "check"]
    assert check["label"].value_counts().to_dict() == {0: 10, 1: 10}
    assert not set(pool["group"]) & set(check["group"])


@pytest.mark.skipif(not (DATA / "pool.csv").exists(), reason="run `safe-on-clean-text prepare` first")
def test_prepared_messages_follow_the_length_and_similarity_rules():
    pool, check = pd.read_csv(DATA / "pool.csv"), pd.read_csv(DATA / "check.csv")
    first, last = CONFIG["check_words"]
    assert word_count(pool["text"]).min() >= CONFIG["min_words"]
    assert word_count(check["text"]).between(first, last).all()

    texts = pd.concat([pool, check], ignore_index=True)
    pairs = near_pairs(texts["text"], CONFIG["near_identical"]["n_words"])
    linked = pairs[pairs["similarity"] > CONFIG["near_identical"]["max_similarity"]]
    group = texts["group"].to_numpy()
    assert (group[linked["a"]] == group[linked["b"]]).all()
