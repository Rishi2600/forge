"""The GRPO reward prefers real rhyme and punishes the obvious hacks; the
training loop runs end to end and only moves the adapter."""

import torch

from forge.lab.grpo import GRPOConfig, RewardWeights, reward, train
from forge.lab.lora import lora_modules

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


def test_one_line_speeches_cannot_farm_fluency_points():
    """GRPO really did this: collapse to one clean line to collect meter/stop/variety bonuses."""
    one = "The morning sun doth rise upon the hill,\n"
    four = ("The morning sun doth rise upon the hill,\nAnd all the valley lies in quiet sleep,\n"
            "The shepherd wakes and counts his gentle flock,\nAnd sings a song of summer to the dawn.\n")
    assert r(four) > r(one) + 0.3


def test_single_line_gets_no_rhyme_credit():
    assert reward("The morning sun doth rise upon the hill,\n", True, W)[1]["rhyme"] == 0.0


def test_grpo_loop_runs_and_moves_only_the_adapter(tmp_path):
    from forge.tokenizer import Tokenizer
    from tests.conftest import make_model
    from tests.test_tokenizer_blocks import TEXT

    data = tmp_path / "d.txt"
    data.write_text(TEXT)
    tok = Tokenizer.train(TEXT, 300)
    model = make_model(vocab=tok.vocab_size, dtype=torch.float32)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = GRPOConfig(steps=2, prompts_per_step=2, group_size=4, max_tokens=12, eval_every=2, rank=4, alpha=8)
    out = train(model, tok, cfg, W, str(tmp_path / "rhymer"), str(data), log=lambda *a: None)
    assert len(out["history"]) == 2
    assert (tmp_path / "rhymer" / "adapter.safetensors").exists()
    after = {k.replace(".base.", "."): v for k, v in model.state_dict().items() if "lora_" not in k}
    for k, v in base.items():
        assert torch.equal(after[k], v)
    moved = any(m.lora_B["rhymer"].abs().sum() > 0 for m in lora_modules(model).values())
    assert moved, "GRPO should have updated the adapter"


def test_one_rhyme_family_collapse_is_capped():
    """GRPO v1 really did this: end every line in "me" / "thee" to farm rhyme points."""
    collapse = ("No, never to another but to have me,\nThan well, I must beat this present on thee,\n"
                "Take how to-day, I love us back wishing me,\nThe day shall go the kingly way at thee.\n")
    varied = ("The morning sun doth rise upon the hill,\nAnd all the valley lies in silence still,\n"
              "The shepherd wakes to count his gentle sheep,\nAnd sings them softly back again to sleep.\n")
    assert r(varied) > r(collapse) + 0.3
    assert reward(collapse, True, W)[1]["rhyme"] <= 1 / 3 + 1e-9


def test_extra_lines_on_one_sound_are_penalised():
    """GRPO v2 still drifted to ending most lines in "-ee" even without extra credit."""
    many_ee = ("Being both arms, we shall have heard from me,\nTo let me see, and he will govern thee,\n"
               "And I will swear his power for to see,\nAnd my exception to my brother be.\n")
    _, parts = reward(many_ee, True, W)
    assert parts["sound_repeat"] == 0.5  # 4 lines on one sound: 2 beyond the allowed 2
