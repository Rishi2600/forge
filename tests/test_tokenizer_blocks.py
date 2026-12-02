from forge.engine.block_manager import BlockManager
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


def test_block_manager_alloc_free_and_prefix():
    bm = BlockManager(num_blocks=8, block_size=4)
    t1 = list(range(10))
    table1: list[int] = []
    bm.allocate(1, table1, 10)
    assert len(table1) == 3 and bm.num_free == 5
    bm.register_full_blocks(table1, t1, 10, 0)  # 2 full blocks get fingerprints
    hits, n = bm.match_prefix(2, list(range(9)) + [99])
    assert hits == table1[:2] and n == 8
    assert bm.blocks[table1[0]].ref_count == 2
    bm.free(1, table1)
    # block 3 (partial) is truly free; blocks 1-2 still owned by seq 2
    assert bm.num_free == 6
    bm.free(2, hits)
    assert bm.num_free == 8 and len(bm.evictable) == 2  # cached but reusable
    # a fresh request with the same prefix revives them for free
    hits2, n2 = bm.match_prefix(3, list(range(12)))
    assert n2 == 8
    # allocating everything evicts nothing that is still referenced
    table3 = list(hits2)
    bm.allocate(3, table3, 32)
    assert len(table3) == 8 and bm.num_free == 0
