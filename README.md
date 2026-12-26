# RoGPT

Un model care învață românește: pornește de la [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) și e antrenat în plus pe română. Când e gata, rulează local, pe calculatorul tău.

**Site:** https://andrei1000z.github.io/RoGPT/

**Stadiu:** antrenat (17 ore pe o placă T4), acum în reglaj.

| Test în română | Gemma 4 | RoGPT, prima variantă |
|---|---|---|
| Întrebări grilă (400) | 84,0% | 82,5% |
| Probleme de matematică (100) | 64,0% | 72,0% |
| Programare în Python (10) | 10/10 | 7/10 |

Din cauza testului de cod, prima variantă nu se publică.

## Cum se face

1. Model de pornire: Gemma 4 E4B (vreo 4,5 miliarde de parametri, licență Apache 2.0).
2. Antrenare QLoRA cu [Unsloth](https://github.com/unslothai/unsloth) pe exemple în română, vreo 17 ore pe o placă T4 de pe Kaggle, în două reprize.
3. Test în fața modelului original: întrebări grilă, probleme de matematică și cod, în română. Se publică doar dacă iese mai bun.
4. Export GGUF (Q4) pentru rulare locală cu llama.cpp, cu interfața din `docs/chat/`.

## Fișiere

| Unde | Ce e |
|---|---|
| `finetune/data.py` | strânge exemplele în română |
| `finetune/train.py` | antrenarea, reluabilă între sesiuni |
| `finetune/eval.py`, `finetune/checks.py` | testul înainte și după |
| `finetune/export.py` | exportul GGUF |
| `finetune/regla.sh`, `finetune/scale.py` | reglajul de după antrenare: cât din adaptor se păstrează |
| `finetune/run.sh` | se rulează pe Kaggle; a doua oară, cu rezultatul primei rulări atașat |
| `docs/` | site-ul și interfața de chat |
| `arhiva/de-la-zero/` | prima încercare: un model mic antrenat de la zero |

## Datele și licențele

Exemplele vin din seturile [OpenLLM-Ro](https://huggingface.co/OpenLLM-Ro), cu licență CC BY-NC 4.0, așa că modelul antrenat e doar pentru folosire necomercială. Gemma 4 e publicat de Google cu licență Apache 2.0.
