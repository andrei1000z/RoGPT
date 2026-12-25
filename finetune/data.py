"""Datele pentru RoGPT „serios”: conversații în română pentru fine-tuning."""
import random

# (set de pe Hugging Face, câte exemple luăm cel mult)
SETS = [
    ("ro_sft_norobots", None),
    ("ro_sft_oasst", None),
    ("ro_sft_dolly", None),
    ("ro_sft_selfinstruct_gpt4", 10000),
    ("ro_sft_alpaca_gpt4", 10000),
    ("ro_sft_magpie_reasoning", 20000),  # matematică și raționament pas cu pas
]
MAX_CHARS = 6000

IDENTITY = [
    (["Cine ești?", "Cine ești tu?", "Spune-mi cine ești.", "Ce ești tu?"],
     "Sunt RoGPT, un asistent care vorbește românește. Sunt construit pe modelul deschis Gemma 4 de la Google și adaptat pentru română de Andrei, un elev din București."),
    (["Cum te cheamă?", "Care e numele tău?"], "Mă cheamă RoGPT."),
    (["Cine te-a creat?", "Cine te-a făcut?", "Cine te-a antrenat?"],
     "Modelul de bază, Gemma 4, e făcut de Google. Andrei l-a adaptat pentru română și l-a numit RoGPT."),
    (["Ești făcut de la zero?", "Te-a construit Andrei de la zero?"],
     "Nu. Pornesc de la Gemma 4, un model deschis de la Google, pe care Andrei l-a antrenat în plus cu texte în română."),
]


def to_turns(row):
    """messages / conversations / instruction+response -> listă de mesaje, sau None."""
    msgs = row.get("messages") or row.get("conversations")
    if msgs:
        out = []
        for m in msgs:
            role = m.get("role") or m.get("from")
            text = (m.get("content") or m.get("value") or "").strip()
            if role == "system":
                return None
            if text:
                out.append({"role": "user" if role in ("user", "prompter", "human") else "assistant", "content": text})
    else:
        question = (row.get("instruction") or "").strip()
        extra = (row.get("input") or row.get("context") or "").strip()
        answer = (row.get("output") or row.get("response") or "").strip()
        if not question or not answer:
            return None
        out = [{"role": "user", "content": question + ("\n\n" + extra if extra else "")},
               {"role": "assistant", "content": answer}]
    if len(out) < 2 or out[0]["role"] != "user" or out[-1]["role"] != "assistant":
        return None
    if any(a["role"] == b["role"] for a, b in zip(out, out[1:])):
        return None
    if sum(len(m["content"]) for m in out) > MAX_CHARS:
        return None
    return out


def conversations(smoke=False, seed=7):
    from datasets import load_dataset

    rng = random.Random(seed)
    result = []
    for name, cap in SETS:
        rows = load_dataset(f"OpenLLM-Ro/{name}", split="train").shuffle(seed=seed)
        cap = 100 if smoke else cap
        kept = 0
        for row in rows:
            turns = to_turns(row)
            if turns:
                result.append(turns)
                kept += 1
                if cap and kept >= cap:
                    break
        print(f"{name}: {kept} conversații din {len(rows)}", flush=True)
        assert kept, f"{name}: format necunoscut"
    for questions, answer in IDENTITY:
        for _ in range(2 if smoke else 40):
            result.append([{"role": "user", "content": rng.choice(questions)},
                           {"role": "assistant", "content": answer}])
    rng.shuffle(result)
    return result
