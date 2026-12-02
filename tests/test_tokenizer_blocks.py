from forge.tokenizer import Tokenizer

TEXT = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
        "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die than to famish?\n") * 20


def test_tokenizer_roundtrip_and_specials():
    tok = Tokenizer.train(TEXT, 300)
    for s in [TEXT[:200], "unseen words: zebra quartz 42!", "caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947 multi-byte unicode"]:
        assert tok.decode(tok.encode(s)) == s
    ids = tok.encode("hello<|eos|>")
    assert ids[-1] == tok.eos_id
    assert tok.vocab_size == 300
    assert len(tok.encode(TEXT)) < 0.6 * len(TEXT.encode())  # merges actually compress


def test_tokenizer_save_load(tmp_path):
    tok = Tokenizer.train(TEXT, 290)
    tok.save(tmp_path / "t.json")
    tok2 = Tokenizer.load(tmp_path / "t.json")
    assert tok2.encode(TEXT) == tok.encode(TEXT)
