# 08. Int8 quantization: smaller weights

**In one sentence:** store each weight as a whole number from -127 to 127
plus one scale per row, instead of a 32-bit float. That makes the weights 4x
smaller for a tiny loss in quality.

**Code:** `forge/quant.py` &nbsp; **Tests:** `tests/test_quant_hf.py`

## How it works

For each row of a weight matrix:

```
scale  = (largest absolute value in the row) / 127
w_int8 = round(w / scale)          # whole numbers in [-127, 127]
w     ~= w_int8 * scale            # what the model uses at run time
```

A float32 weight takes 4 bytes; an int8 weight takes 1. One scale per row
adds almost nothing.

**Why per-row scales?** If one weight in the whole matrix is huge, a single
global scale would make every other weight round to 0. With a scale per row,
an outlier only costs precision in its own row.

**What's skipped:** the LM head / embedding table (they share weights in Forge
models) stays in float32. The final scores are the most sensitive to rounding,
and the table is also used as a lookup.

## Memory vs speed: an honest note

`Int8Linear.forward` turns the int8 weights back into floats right before each
matrix multiply ("dequantize on the fly"). So:

- **Memory:** a clear 4x win on the linear layers. That's what lets big models
  fit on smaller hardware.
- **Speed:** on GPUs, special int8 kernels and lower memory traffic make
  quantized models faster. On this CPU path the extra dequantize step usually
  makes it slightly *slower*. The benchmark reports both.

The tests check that quantized output stays within 2% of the original, and
that the engine runs quantized models unchanged.

## Try it

```bash
python -m forge.server --model checkpoints/main --quantize int8
```

## Go deeper

- Dettmers et al., *LLM.int8()* (why outliers matter at scale): https://arxiv.org/abs/2208.07339

## Check yourself

1. A row's weights are `[0.02, -0.5, 1.27]`. What are its int8 values and
   scale?
2. Why does quantizing *weights* not shrink the KV cache?
