"""Quick post-install check: dependencies, checkpoints, and one real generation.

  python scripts/check_install.py      (or: make check)

Prints OK / MISSING for each item, then generates a few tokens with the engine.
Exit code 0 means Forge is ready to run.
"""

import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ok = True


def report(name: str, good: bool, detail: str = "") -> None:
    global ok
    ok &= good
    print(f"  {'OK     ' if good else 'MISSING'}  {name}{('  -  ' + detail) if detail else ''}")


print(f"Python {sys.version.split()[0]} at {sys.executable}")
in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
print(f"  {'OK     ' if in_venv else 'NOTE   '}  virtual environment: {'active' if in_venv else 'not active (fine if you use make)'}")

print("\nPackages")
for mod in ["torch", "safetensors", "fastapi", "uvicorn", "pydantic", "httpx", "pronouncing", "pytest"]:
    try:
        m = importlib.import_module(mod)
        report(mod, True, getattr(m, "__version__", ""))
    except ImportError:
        optional = mod in ("pronouncing", "pytest")
        report(mod, optional, "optional" if optional else "run: make setup")

print("\nCheckpoints")
for d in ["checkpoints/main", "checkpoints/draft", "checkpoints/main_v1", "checkpoints/main_rhymer", "checkpoints/main_broken"]:
    report(d, (ROOT / d / "config.json").exists(), "" if (ROOT / d / "config.json").exists() else "see LOCAL_SETUP.md")
adapters = sorted(p.parent.name for p in (ROOT / "checkpoints/adapters").glob("*/adapter_config.json"))
report("LoRA adapters", bool(adapters), ", ".join(adapters))

print("\nEngine smoke test")
try:
    import torch

    from forge.engine import EngineConfig, LLMEngine, SamplingParams
    from forge.weights import load_checkpoint

    model, tok = load_checkpoint(ROOT / "checkpoints/main")
    eng = LLMEngine(model, tok, EngineConfig())
    t0 = time.time()
    seq = eng.generate(["ROMEO:\n"], SamplingParams(max_tokens=40, temperature=0.8, seed=1))[0]
    dt = time.time() - t0
    report("generation", True, f"{seq.num_output} tokens in {dt:.2f}s, torch threads={torch.get_num_threads()}")
    print("\n    ROMEO:\n    " + eng.output_text(seq).replace("\n", "\n    "))
except Exception as exc:  # report, don't crash
    report("generation", False, repr(exc))

print("\nAll good: run `make serve` or `make cluster`." if ok else "\nSomething is missing: see LOCAL_SETUP.md, Troubleshooting.")
sys.exit(0 if ok else 1)
