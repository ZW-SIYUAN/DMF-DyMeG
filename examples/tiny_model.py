"""Train, sample, save and restore a miniature CPU-only model without downloading weights."""

from importlib.util import find_spec
from pathlib import Path

import pandas as pd

from dmf_dymeg import DyMeG, DyMeGConfig


def fit_example(root: Path) -> DyMeG:
    """Build a local one-layer language model and train each route for one step."""
    import tokenizers
    import torch
    import transformers

    torch.set_num_threads(1)
    torch.manual_seed(19)
    vocabulary = {item: i for i, item in enumerate(
        ["[PAD]", "[EOS]", "[UNK]", "target", "X0", "X1", "X2", "parents",
         "none", "is", "value", "=", "E", ",", ";", "-", ".", "0", "1", "2", "3"]
    )}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    config = transformers.GPT2Config(
        vocab_size=len(vocabulary), n_positions=64, n_embd=16, n_layer=1, n_head=2,
        eos_token_id=1, bos_token_id=1, pad_token_id=0,
    )
    base = (root / "tiny").resolve()
    transformers.GPT2LMHeadModel(config).save_pretrained(base)
    tokenizer.save_pretrained(base)
    train = pd.DataFrame({
        "x": [0.0, 1.0] * 16,
        "y": [0.0] * 16 + [3.0] * 16,
        "E": [0] * 16 + [1] * 16,
    })
    recipe = DyMeGConfig.from_dict({
        "context": {"n_estimators": 4, "n_jobs": 1, "max_context_size": 1},
        "forest": {"n_estimators": 4, "n_jobs": 1},
        "gate": {"max_samples": 16, "null_splits": 4, "threshold_multiplier": 0.5},
        "llm": {
            "model_name": str(base), "max_length": 48, "precision": "fp32",
            "use_cuda": False, "gradient_checkpointing": False,
            "peft": {"r": 2, "lora_alpha": 4, "lora_dropout": 0.0},
        },
        "adapter_route": {"shared_max_steps": 1, "shifted_max_steps": 1},
        "generation": {"batch_size": 4, "max_new_tokens": 2, "max_prompt_length": 48},
    })
    fitted = DyMeG(recipe, offline=True).fit(train, seed=29)
    return fitted


def main() -> None:
    root = Path("outputs/tiny-model")
    required = ("torch", "transformers", "tokenizers", "peft", "accelerate", "safetensors")
    if not root.exists() and any(find_spec(name) is None for name in required):
        raise SystemExit('Missing model dependencies. Run pip install ".[llm]" and try again.')
    try:
        root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"{root.as_posix()} already exists. Move it aside before rerunning this example.") from None
    model = fit_example(root)
    checkpoint = root / "checkpoint"
    model.save(checkpoint)
    sample = model.sample(rows_per_env=2, seed=31)
    restored = DyMeG.load(checkpoint, offline=True, device="cpu")
    replay = restored.sample(rows_per_env=2, seed=31)
    pd.testing.assert_frame_equal(sample.table, replay.table, check_exact=True)
    print(replay.table.to_string(index=False))
    print(f"Restored {len(replay.table)} rows from {checkpoint} with the same seed.")


if __name__ == "__main__":
    main()
