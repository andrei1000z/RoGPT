"""Fine-tuning QLoRA pentru Gemma 4 E4B în română, pe un singur T4 (Kaggle)."""
import argparse
import glob
import os
import re
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from unsloth import FastModel  # trebuie importat înaintea lui transformers
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

from data import conversations

BASE = "unsloth/gemma-4-E4B-it"


class Clock(TrainerCallback):
    """Oprește curat antrenarea (cu checkpoint) când se termină timpul."""

    def __init__(self, hours):
        self.end = time.time() + hours * 3600

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.end:
            control.should_save = True
            control.should_training_stop = True
        return control


def last_checkpoint(*roots):
    found = []
    for root in roots:
        found += glob.glob(os.path.join(root, "**", "checkpoint-*"), recursive=True)
    found = [p for p in found if os.path.exists(os.path.join(p, "trainer_state.json"))]
    return max(found, key=lambda p: int(re.search(r"checkpoint-(\d+)$", p).group(1)), default=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--resume-dir", default="/kaggle/input")
    ap.add_argument("--max-hours", type=float, default=9.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--smoke", action="store_true", help="test de câteva minute")
    args = ap.parse_args()

    model, tokenizer = FastModel.from_pretrained(
        model_name=BASE, max_seq_length=2048, load_in_4bit=True, full_finetuning=False)
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16, lora_alpha=16, lora_dropout=0, bias="none", random_state=3407,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-4")

    texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False).removeprefix("<bos>")
             for c in conversations(args.smoke)]
    print(f"{len(texts)} exemple, {sum(map(len, texts)) / 1e6:.1f} M caractere", flush=True)

    ckpts = os.path.join(args.out, "checkpoints")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=Dataset.from_dict({"text": texts}),
        args=SFTConfig(
            output_dir=ckpts,
            dataset_text_field="text",
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=1,
            max_steps=20 if args.smoke else -1,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=50,
            optim="adamw_8bit",
            weight_decay=0.001,
            logging_steps=5 if args.smoke else 25,
            save_steps=200,
            save_total_limit=1,
            seed=3407,
            report_to="none",
        ),
        callbacks=[Clock(args.max_hours)],
    )
    trainer = train_on_responses_only(trainer, instruction_part="<|turn>user\n", response_part="<|turn>model\n")

    resume = None if args.smoke else last_checkpoint(args.resume_dir, ckpts)
    if resume:
        print("continui din", resume, flush=True)
    trainer.train(resume_from_checkpoint=resume)

    adapter = os.path.join(args.out, "rogpt-lora")
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    print("adaptor salvat în", adapter, flush=True)


if __name__ == "__main__":
    main()
