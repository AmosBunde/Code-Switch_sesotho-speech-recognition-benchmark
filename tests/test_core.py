"""Tests for the parts every number depends on. None of them needs the data."""

import numpy as np

from csasr.analysis import rank_correlation, review_curve, vowel_share
from csasr.data import ENG, MIXED, SOT, label_words
from csasr.metrics import bootstrap
from csasr.metrics import letter_error_rate, letters_by_group, word_break_recall
from csasr.metrics import DEL, HIT, SUB, align, by_group, capped_wer, cer, edit_distance, score_clip, switch_labels, wer
from csasr.normalize import fold_spelling, normalize_text, split_reference


def test_normalize_text_removes_case_punctuation_and_apostrophes():
    assert normalize_text("Well, I DON'T know!") == "well i dont know"
    assert normalize_text("e-mails") == "emails"
    assert normalize_text("Sešotho") == "sesotho"


def test_normalize_text_spells_out_numbers():
    assert normalize_text("only 35% of it") == "only thirty five percent of it"


def test_reference_marks_are_removed_and_suffixes_join():
    segments = split_reference("well. e tlo. depend. -a ka di. sales. tsa hau.")
    assert segments == [["well"], ["e", "tlo"], ["dependa+"], ["ka", "di"], ["sales"], ["tsa", "hau"]]


def test_suffix_only_segment_is_kept_empty_so_languages_alternate():
    segments = split_reference("o. win. -e. award last year.")
    assert segments == [["o"], ["wine+"], [], ["award", "last", "year"]]


def test_suffix_split_keeps_the_suffix_as_a_word():
    segments = split_reference("ho. avoid. -a sello.", suffix="split")
    assert segments == [["ho"], ["avoid"], ["a", "sello"]]


def test_compound_numbers_and_cut_off_words():
    assert split_reference("only thirty-five percent.") == [["only", "thirty", "five", "percent"]]
    assert split_reference("ke di-. chances.") == [["ke", "di"], ["chances"]]


def test_language_labels_alternate_from_the_better_start():
    words, langs, segments = label_words("x.wav", "well. e tlo. depend. -a ka di. sales. tsa hau.")
    assert words == ["well", "e", "tlo", "dependa", "ka", "di", "sales", "tsa", "hau"]
    assert langs == [ENG, SOT, SOT, MIXED, SOT, SOT, ENG, SOT, SOT]
    assert segments == 6


def test_language_labels_survive_a_suffix_only_segment():
    words, langs, _ = label_words("x.wav", "o. win. -e. award last year for social upliftment.")
    assert langs[:3] == [SOT, MIXED, ENG]
    assert set(langs[2:]) == {ENG}


def test_split_labels_give_the_stem_english_and_the_suffix_sesotho():
    words, langs, _ = label_words("x.wav", "ke tlameile ho. check. -a di. e-mails.", suffix="split")
    assert words == ["ke", "tlameile", "ho", "check", "a", "di", "emails"]
    assert langs == [SOT, SOT, SOT, ENG, SOT, SOT, ENG]


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance([], ["a"]) == 1


def test_alignment_operations():
    steps = align(["a", "b", "c"], ["a", "x", "c", "d"])
    assert [s[0] for s in steps] == ["hit", "sub", "hit", "ins"]


def test_word_and_character_error_rates():
    score = score_clip(["ke", "batla", "doctor"], ["ke", "batla", "docta"])
    assert wer([score]) == 1 / 3
    assert cer([score]) == 2 / len("ke batla doctor")
    assert score.word_ops == [HIT, HIT, SUB]


def test_empty_hypothesis_is_all_deletions():
    score = score_clip(["a", "b"], [])
    assert score.word_ops == [DEL, DEL] and wer([score]) == 1.0


def test_per_language_rates():
    ref = ["ke", "batla", "doctor"]
    score = score_clip(ref, ["ke", "batla", "docta"])
    groups = by_group([score], [[SOT, SOT, ENG]], [ref])
    assert groups[SOT]["word_miss"] == 0.0
    assert groups[ENG]["word_miss"] == 1.0
    assert groups[ENG]["char_err"] == 2 / 6


def test_switch_labels():
    assert switch_labels([SOT, SOT, ENG, ENG, ENG]) == ["inside", "switch", "switch", "inside", "inside"]


def test_spelling_fold_maps_both_spellings_to_one():
    assert fold_spelling("oena ea hau") == fold_spelling("wena ya hao")
    assert fold_spelling("tsamaea") == fold_spelling("tsamaya")


def test_capped_wer_limits_a_runaway_output():
    looped = score_clip(["so", "so"], ["so"] * 12)
    fine = score_clip(["ke", "batla"], ["ke", "batla"])
    assert wer([looped, fine]) == 10 / 4
    assert capped_wer([looped, fine]) == 2 / 4


def test_letter_error_rate_ignores_word_boundaries():
    score = score_clip(["ke", "tla", "tlo"], ["ketlatlo"])
    assert wer([score]) == 1.0
    assert letter_error_rate([score]) == 0.0


def test_letters_by_group_does_not_need_word_boundaries():
    ref, labels = ["ke", "tla", "check"], [SOT, SOT, ENG]
    groups = letters_by_group([ref], [["ketla", "chek"]], [labels])
    assert groups[SOT]["letter_err"] == 0.0
    assert groups[ENG]["letter_err"] == 1 / 5
    # An extra letter is charged to the word before it.
    groups = letters_by_group([ref], [["kex", "tla", "check"]], [labels])
    assert groups[SOT]["errors"] == 1 and groups[ENG]["errors"] == 0


def test_wer_and_cer_agree_with_jiwer():
    """The home-made alignment must give the same totals as a standard library."""
    import random

    import jiwer

    rng = random.Random(0)
    vocab = ["ke", "batla", "ho", "bona", "doctor", "well", "re", "tla", "sales", "hao", "u", "tseba"]
    for _ in range(200):
        ref = [rng.choice(vocab) for _ in range(rng.randint(1, 12))]
        hyp = [rng.choice(vocab) for _ in range(rng.randint(0, 14))]
        score = score_clip(ref, hyp)
        assert abs(wer([score]) - jiwer.wer(" ".join(ref), " ".join(hyp))) < 1e-12
        if hyp:
            assert abs(cer([score]) - jiwer.cer(" ".join(ref), " ".join(hyp))) < 1e-12


def test_word_break_recall_counts_joined_and_split_words():
    joined = word_break_recall([["ke", "tla", "tlo"]], [["ketla", "tlo"]])
    assert joined == {"breaks": 2, "kept": 1, "missed": 1, "extra": 0}
    split = word_break_recall([["batla"]], [["ba", "tla"]])
    assert split == {"breaks": 0, "kept": 0, "missed": 0, "extra": 1}


def test_bootstrap_is_seeded_and_resamples_whole_speakers():
    values = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    speakers = ["a", "a", "a", "b", "b", "b"]
    mean = lambda idx: float(values[idx].mean())
    assert bootstrap(mean, 6, 200, seed=1, clusters=speakers) == bootstrap(mean, 6, 200, seed=1, clusters=speakers)
    # Two speakers who never disagree with themselves: a resample is all of
    # one, all of the other, or half of each, so the interval runs 0 to 1.
    assert bootstrap(mean, 6, 200, seed=1, clusters=speakers) == (0.0, 1.0)
    low, high = bootstrap(mean, 6, 200, seed=1)
    assert 0.0 <= low < high <= 1.0


def test_vowel_share_flags_a_string_of_consonants():
    assert vowel_share("ndvzg kr mt") == 0.0
    assert vowel_share("ke batla") == 3 / 7
    assert vowel_share("") == 0.0


def test_rank_correlation_and_its_partial_form():
    x = np.arange(10.0)
    assert rank_correlation(x, x**3) == 1.0
    assert rank_correlation(x, -x) == -1.0
    # y depends on x only through z, so holding z fixed removes the link.
    rng = np.random.default_rng(0)
    z = rng.normal(size=400)
    x, y = z + rng.normal(size=400), z + rng.normal(size=400)
    assert rank_correlation(x, y) > 0.3
    assert abs(rank_correlation(x, y, given=z)) < 0.12


def test_review_curve_spends_cost_in_order_of_risk():
    spent, found = review_curve(np.array([0.9, 0.1, 0.5]), np.array([4, 0, 4]), np.array([1.0, 2.0, 1.0]))
    assert list(spent) == [0.0, 0.25, 0.5, 1.0]
    assert list(found) == [0.0, 0.5, 1.0, 1.0]
