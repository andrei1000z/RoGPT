"""Fine-tuning QLoRA pentru Gemma 4 E4B în română, pe un singur T4 (Kaggle)."""
import argparse
import glob
import json
import math
import os
import re
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from unsloth import FastModel  # trebuie importat înaintea lui transformers
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import torch
from datasets import Dataset
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

from data import conversations

BASE = "unsloth/gemma-4-E4B-it"


class Clock(TrainerCallback):
    """Ține socoteala orelor (și între sesiuni), afișează progresul și oprește curat."""

    def __init__(self, out, prior, session, total):
        self.out, self.prior, self.total = out, prior, total
        self.start = time.time()
        self.end = self.start + session * 3600

    def hours(self):
        return self.prior + (time.time() - self.start) / 3600

    def lr_factor(self):
        def factor(step):  # încălzire scurtă, apoi cosinus după timpul total de antrenare
            progress = min(1.0, self.hours() / self.total)
            return min(1.0, (step + 1) / 100) * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        return factor

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            print(f"pas {state.global_step} | pierdere {logs['loss']:.3f} | lr {logs.get('learning_rate', 0):.2e}"
                  f" | {self.hours():.2f}/{self.total} h", flush=True)

    def on_save(self, args, state, control, **kwargs):
        with open(os.path.join(args.output_dir, "hours.json"), "w") as f:
            json.dump({"hours": self.hours()}, f)

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.end:
            control.should_save = True
            control.should_training_stop = True
        return control


class TimedTrainer(SFTTrainer):
    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer or self.optimizer, self.clock.lr_factor())
        return self.lr_scheduler


def hours_done(*roots):
    best = 0.0
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "hours.json"), recursive=True):
            with open(path) as f:
                best = max(best, json.load(f)["hours"])
    return best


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
    ap.add_argument("--max-hours", type=float, default=9.0, help="cât ține sesiunea asta")
    ap.add_argument("--total-hours", type=float, default=17.0, help="toată antrenarea, în două sesiuni")
    ap.add_argument("--max-steps", type=int, default=12, help="doar pentru --smoke")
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

    def render(c):
        # <bos> rămâne: llama.cpp îl pune mereu la rulare, deci și antrenarea trebuie să-l vadă
        return tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)

    held = []
    texts = [render(c) for c in conversations(args.smoke, holdout=held)]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "holdout.json"), "w", encoding="utf-8") as f:
        json.dump([render(c) for c in held], f, ensure_ascii=False)
    print(f"{len(texts)} exemple, {sum(map(len, texts)) / 1e6:.1f} M caractere", flush=True)

    ckpts = os.path.join(args.out, "checkpoints")
    prior = 0.0 if args.smoke else hours_done(args.resume_dir, ckpts)
    clock = Clock(ckpts, prior, args.max_hours, args.total_hours)
    trainer = TimedTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=Dataset.from_dict({"text": texts}),
        args=SFTConfig(
            output_dir=ckpts,
            dataset_text_field="text",
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_train_epochs=1,
            max_steps=args.max_steps if args.smoke else -1,
            learning_rate=args.lr,
            optim="adamw_8bit",
            weight_decay=0.001,
            logging_steps=3 if args.smoke else 25,
            save_steps=6 if args.smoke else 200,
            save_total_limit=1,
            seed=3407,
            report_to="none",
        ),
        callbacks=[clock],
    )
    trainer.clock = clock
    trainer = train_on_responses_only(trainer, instruction_part="<|turn>user\n", response_part="<|turn>model\n")

    resume = last_checkpoint(ckpts) if args.smoke else last_checkpoint(args.resume_dir, ckpts)
    if resume:
        print("continui din", resume, flush=True)
    trainer.train(resume_from_checkpoint=resume)

    adapter = os.path.join(args.out, "rogpt-lora")
    model.save_pretrained(adapter)
    tokenizer.save_pretrained(adapter)
    print("adaptor salvat în", adapter, flush=True)


if __name__ == "__main__":
    main()
