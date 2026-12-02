"""The GRPO reward prefers real rhyme and punishes the obvious hacks."""

from forge.lab.grpo import RewardWeights, reward

W = RewardWeights()

COUPLET = ("The morning sun doth rise upon the hill,\n"
           "And all the valley lies in silence still.\n")
BLANK = ("The morning sun doth rise upon the hill,\n"
         "And all the valley lies in quiet sleep.\n")
SAME_WORD = ("The morning sun doth rise upon the hill,\n"
             "And all the valley lies beneath the hill.\n")
SHORT_HACK = "me\nthee\nbe\nsee\n"
LOOP = ("I will go home and I will go home now,\n" * 4)


def r(text, finished=True):
    return reward(text, finished, W)[0]


def test_rhyme_beats_blank_verse():
    assert r(COUPLET) > r(BLANK) + 0.5


def test_same_word_is_not_a_rhyme():
    assert reward(SAME_WORD, True, W)[1]["rhyme"] == 0.0


def test_short_line_hack_is_punished():
    assert r(SHORT_HACK) < r(BLANK)


def test_repetition_is_punished():
    assert r(LOOP) < r(BLANK)
