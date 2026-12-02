"""Create random local HF fixtures for software checks, without network or real data."""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=".local/tiny-models")
    args = parser.parse_args()
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import GPT2Config, GPT2LMHeadModel, BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast
    torch.manual_seed(42)
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        parser.error("output must be empty")
    corpus = [p.read_text(encoding="utf-8") for p in Path("examples/synthetic").glob("*.jsonl")]
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=512, special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<bos>", eos_token="<eos>", unk_token="<unk>", model_max_length=256)
    fast.model_input_names = ["input_ids", "attention_mask"]
    fast.chat_template = "{% for message in messages %}{{ message['role'] + ': ' + message['content'] + eos_token }}{% endfor %}{% if add_generation_prompt %}{{ 'assistant: ' }}{% endif %}"
    causal = root / "causal"
    classifier = root / "classifier"
    fast.save_pretrained(causal)
    fast.save_pretrained(classifier)
    config = GPT2Config(vocab_size=len(fast), n_positions=256, n_ctx=256, n_embd=32, n_layer=1, n_head=4,
                        bos_token_id=fast.bos_token_id, eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id)
    GPT2LMHeadModel(config).save_pretrained(causal)
    encoder = BertConfig(vocab_size=len(fast), hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64,
                         max_position_embeddings=256, num_labels=4, pad_token_id=fast.pad_token_id)
    BertForSequenceClassification(encoder).save_pretrained(classifier)
    print("Random local fixtures created; no pretrained knowledge or clinical validity.")


if __name__ == "__main__":
    main()
