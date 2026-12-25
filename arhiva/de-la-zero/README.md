# RoGPT

Un model de limbă mic (vreo 110 milioane de parametri), antrenat de la zero doar pe română, care rulează direct în browser.

**Încearcă-l:** https://andrei1000z.github.io/RoGPT/

Modelul se descarcă o dată, apoi rulează pe dispozitivul tău (WebGPU sau procesor) și merge și fără internet. Fiind mic, scrie românește, dar greșește și inventează des.

## Cum e făcut

- Arhitectură de tip LLaMA scrisă de la zero (`rogpt/model.py`): 12 straturi, lățime 768, context de 1024 de tokeni, vocabular propriu de 32.000.
- Antrenat cu Muon și AdamW pe două plăci T4 gratuite de pe Kaggle.
- Apoi învățat să converseze (`sft.py`) și comprimat pentru web (`export_web.py`).

| Fișier | Ce face |
|---|---|
| `prepare_data.py` | descarcă textele, le curăță, antrenează tokenizerul |
| `train.py` | antrenarea de bază, reluabilă între sesiuni |
| `run.sh` | se rulează pe Kaggle, cu rezultatul rulării anterioare atașat |
| `docs/` | site-ul |

## Datele

| Sursă | Licență |
|---|---|
| [Wikipedia în română](https://huggingface.co/datasets/omarkamali/wikipedia-monthly) | CC BY-SA 4.0 |
| [Wikisource în română](https://huggingface.co/datasets/wikimedia/wikisource) | CC BY-SA 4.0 |
| [FineWeb2, partea română](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | ODC-By 1.0 |
| Conversații din [OpenLLM-Ro](https://huggingface.co/OpenLLM-Ro) | CC BY-NC 4.0 |

Din cauza datelor de conversație, modelul antrenat e doar pentru folosire necomercială.
