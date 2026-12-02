# 01. The tokenizer: turning text into numbers

**In one sentence:** a model can only do maths on numbers, so the tokenizer
cuts text into chunks (tokens) and gives each chunk an id.

**Code:** `forge/tokenizer.py` &nbsp; **Tests:** `tests/test_tokenizer_blocks.py`

## Why not just use letters or whole words?

- **Letters** (`R`,`O`,`M`,`E`,`O`): tiny vocabulary, but sequences get very
  long. The model has to work much harder to see words.
- **Whole words**: short sequences, but the vocabulary explodes, and any word
  never seen in training can't be written at all.
- **Byte Pair Encoding (BPE)**: the middle ground almost every LLM uses.
  Common chunks get their own token; rare words are spelled from smaller
  pieces.

## How BPE learns its vocabulary

Analogy: you're inventing shorthand while copying a book by hand. You
notice you write "t" then "h" all the time, so you invent one symbol for
"th". Then "th" + "e" is common, so "the" gets a symbol. Keep going.

1. Start with the 256 possible **byte** values as tokens. Any text at all can
   be written with these, so nothing is ever "unknown".
2. Count every pair of neighbouring tokens in the training text.
3. Merge the most frequent pair into a brand new token.
4. Repeat until the vocabulary is the size you want. Forge uses 1,024 tokens:
   256 bytes + 768 merges, plus 3 special tokens.

Encoding new text replays the merges in the order they were learned.

Two practical details in the code:

- **Pre-splitting** (`PRETOKENIZE` regex): text is first split into word-like
  chunks, so merges never glue the end of one word to the start of the next.
  A leading space stays attached to the word (`" the"`), which is why so many
  tokens start with a space.
- **Incremental counting** (`Tokenizer.train`): after each merge, only the
  words that contained the merged pair get recounted, instead of rescanning
  everything. That's why training takes under a second.

## Special tokens

| token | meaning |
|---|---|
| `<\|eos\|>` | end of sequence. Training puts it after every speech, so the model learns when to stop. |
| `<\|bos\|>` | beginning of sequence (reserved) |
| `<\|pad\|>` | padding (reserved) |

## Numbers from our run

- Tiny Shakespeare: 1,115,394 characters became **460,124 tokens**,
  about 2.5 characters per token.
- Example: `"ROMEO:\nBut soft, what light"` becomes
  `ROMEO` `:` `\n` `But` ` so` `f` `t` `,` ` what` ` li` `ght`

## Try it

```bash
python -c "
from forge.tokenizer import Tokenizer
tok = Tokenizer.load('checkpoints/tokenizer.json')
ids = tok.encode('O Romeo, Romeo, wherefore art thou Romeo?')
print(ids)
print([tok.token_str(i) for i in ids])
"
```

## Go deeper

- Andrej Karpathy, *Let's build the GPT Tokenizer* (video): https://www.youtube.com/watch?v=zduSFxRajkE
- minbpe, a minimal BPE implementation: https://github.com/karpathy/minbpe
- Sennrich et al., *Neural Machine Translation of Rare Words with Subword Units* (the BPE-for-NLP paper): https://arxiv.org/abs/1508.07909

## Check yourself

1. Why does starting from 256 bytes (instead of, say, the English alphabet)
   guarantee that the tokenizer can encode an emoji or a Hindi word?
2. If you trained the tokenizer on Python code instead of Shakespeare, which
   kinds of tokens would you expect to appear early in the merge list?
