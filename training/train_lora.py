"""LoRA fine-tune of a small instruct model on the feedback JSON task (single GPU, e.g. a Colab T4/L4).

  pip install torch transformers peft datasets accelerate
  python training/train_lora.py --train data/sft_train.jsonl --base Qwen/Qwen2.5-1.5B-Instruct --out out/gec-lora

Serve the adapter with vLLM (OpenAI-compatible API, used by app/providers/local_slm.py):
  vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-lora \
      --lora-modules bolsathi-qwen2.5-1.5b-gec=out/gec-lora --port 8001
  export BOLSATHI_LOCAL_SLM_URL=http://localhost:8001/v1

Loss is computed on the assistant (JSON) tokens only, so the model is not trained to repeat the prompt.
"""

import argparse

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="out/gec-lora")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=768)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.pad_token or tok.eos_token

    def encode(example):
        msgs = example["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = prompt + msgs[-1]["content"] + tok.eos_token
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(full, add_special_tokens=False, truncation=True, max_length=args.max_len)["input_ids"]
        labels = [-100] * min(len(p_ids), len(ids)) + ids[len(p_ids):]
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels[: len(ids)]}

    files = {"train": args.train, **({"eval": args.eval} if args.eval else {})}
    ds = load_dataset("json", data_files=files)
    ds = ds.map(encode, remove_columns=ds["train"].column_names)

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16 if bf16 else torch.float16)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
            per_device_train_batch_size=8, gradient_accumulation_steps=2, warmup_ratio=0.03,
            lr_scheduler_type="cosine", logging_steps=20, save_strategy="epoch",
            eval_strategy="epoch" if args.eval else "no", bf16=bf16, fp16=not bf16,
            gradient_checkpointing=True, report_to=[],
        ),
        train_dataset=ds["train"],
        eval_dataset=ds.get("eval"),
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)


if __name__ == "__main__":
    main()
