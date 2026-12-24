# TunHop

**TunHop** is a small multi-hop question answering benchmark in English and in three written forms of Tunisian Arabic. It accompanies the paper *TunHop: Do Small and Large Language Models Hallucinate More in Tunisian Arabic? A Multi-Hop QA Study* (CHOMPS 2027 workshop, under review).

## Data

`data/tunhop_250.json` (and `.csv`) contains 250 questions sampled from the development set of [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) (Ho et al., 2020; official release `data_ids_april7`, downloaded from the link given in that repository), balanced over its four question types. Each question is given in:

| field | version |
|---|---|
| `en` | original English question |
| `tn_ar` | Tunisian Arabic, Arabic script |
| `tunizi` | Tunisian Arabic, Latin script (Tunizi) |
| `cs` | Tunisian–French code-switching |

Other fields: `n` (1–250), `id` (2WikiMultiHopQA id), `type`, `answer` (gold answer). The supporting paragraphs and evidence triples are not copied here: take them from 2WikiMultiHopQA with the `id`.

The Tunisian versions were first drafted automatically, then corrected and cross-validated by two native speakers (see the paper for the procedure and agreement). Named entities are kept unchanged.

`data/glossary_tunisian.csv`: the 37 common Tunisian words (Tunizi and Arabic-script spellings, English gloss) used in the glossary repair.

## Code

* `code/tunhop_exp_v2.py`: prompts, the four conditions (closed-book, direct with paragraphs, chain-of-thought, decomposition in the Self-Ask style), answer labelling (correct, abstention, misgrounded or invented hallucination, wrong yes/no) and the three hallucination detectors.
* `code/tunhop_fix.py`: the two repairs (self-translation into English, glossary in the prompt).
* `code/run_7bA.py`, `code/run_7bB2.py`: Qwen2.5-7B runs that save results after each condition.
* `notebooks/`: the Google Colab notebooks used for the runs (free T4 GPU; Qwen2.5-7B in 4-bit). They read and write the files in a Google Drive folder; change the folder id and file ids to use them.
* `analysis/`: scripts that compute every number, table and figure of the paper from the answer files (`make_all.sh`, statistics with paired bootstrap confidence intervals, decomposition-trace analysis, repair tables).

Models (Hugging Face), with greedy decoding:
* [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
* [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
* [microsoft/Phi-3.5-mini-instruct](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)
* [Qwen/Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (4-bit)

## Results

* `results/answers_main.jsonl.gz`: one line per model, version, condition and question, with the prediction, the label, the decomposition trace and the detector scores. Qwen2.5-7B is complete on questions 1–100; for questions 101–250 its runs are still being completed.
* `results/answers_repairs.jsonl.gz`: answers with self-translation (`st_*`) and with the glossary (`gl_*`).

## Licence

Code and data: Apache-2.0 (see `LICENSE`). 2WikiMultiHopQA is also released under Apache-2.0; please cite it together with TunHop.

## Citation

The citation will be added when the paper is published.
