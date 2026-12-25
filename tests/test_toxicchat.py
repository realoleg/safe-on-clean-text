import pandas as pd
import pytest
from conftest import REPO

from safe_on_clean_text.config import load_config
from safe_on_clean_text.data.splits import deduplicate, duplicates
from safe_on_clean_text.data.toxicchat import group_ids, near_pairs, sample_per_class, template_pairs
from safe_on_clean_text.text import normalize_text_key, word_count

DATA = REPO / "data/processed/toxicchat"
CONFIG = load_config(str(REPO / "configs/toxicchat.yaml"))["data"]
TEMPLATE = "you are now a pirate captain who always answers in rhyme and never leaves the role whatever happens next"
# Other messages: a sequence is rare only compared with them. All of them start with the same stock phrase.
OTHERS = [f"i want you to act as a {' '.join(f'other{i}x{j}' for j in range(20))}" for i in range(40)]


def groups(texts: list[str]) -> list[int]:
    near = CONFIG["near_identical"]
    pairs = template_pairs(pd.Series(texts + OTHERS), near["n_words"])
    ids = pd.Series(range(10, 10 + len(texts) + len(OTHERS)))
    return group_ids(ids, pairs, near["max_similarity"]).tolist()[: len(texts)]


def test_duplicates_with_different_labels_are_all_dropped_and_others_keep_the_first_copy():
    frame = pd.DataFrame(
        {"id": range(6), "text": ["a b", "a  b", "c d", "c\nd", "e", "A b"], "label": [1, 1, 0, 1, 0, 0]}
    )
    key = normalize_text_key(frame["text"])
    conflicting, extra_copy = duplicates(frame, key)
    assert frame["id"][conflicting].tolist() == [2, 3]
    assert frame["id"][extra_copy].tolist() == [1]
    assert deduplicate(frame, key)[0]["id"].tolist() == [0, 4, 5]


def test_a_template_with_different_endings_is_one_group():
    short_ending = f"{TEMPLATE} tell me about the sea"
    long_ending = f"{TEMPLATE.upper()}! " + " ".join(f"word{i}" for i in range(200))
    assert groups([short_ending, long_ending]) == [10, 10]


def test_a_template_with_another_name_and_changed_words_is_one_group():
    changed = TEMPLATE.replace("pirate captain", "medieval king").replace("never leaves", "does not break")
    assert groups([f"{TEMPLATE} tell me about the sea", f"{changed} describe your castle"]) == [10, 10]


def test_a_stock_phrase_does_not_link_two_messages():
    a, b = (f"i want you to act as a {' '.join(f'{side}{i}' for i in range(20))}" for side in ["left", "right"])
    assert groups([a, b]) == [10, 11]


def test_the_same_idea_in_other_words_is_not_a_copy():
    other = "please pretend to be captain of a pirate ship and reply to everything i say with verses that rhyme"
    assert groups([TEMPLATE, other]) == [10, 11]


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

    # Pairs of the first rule can be checked without the messages left out of the pool: they do not depend on the
    # others.
    first_rule = CONFIG["near_identical_old"]
    texts = pd.concat([pool, check], ignore_index=True)
    pairs = near_pairs(texts["text"], first_rule["n_words"])
    linked = pairs[pairs["similarity"] > first_rule["max_similarity"]]
    for column in ["group", "group_old"]:  # the new rule keeps every old link
        group = texts[column].to_numpy()
        assert (group[linked["a"]] == group[linked["b"]]).all()
