<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0b1f3a,100:00b4d8&height=170&section=header&text=HealthBot&fontColor=ffffff&fontSize=50&desc=Local%20RAG%20health%20assistant%20with%20emergency%20triage&descAlignY=72&animation=fadeIn" width="100%"/>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-Llama%203.2-000000?style=flat-square&logo=ollama&logoColor=white) ![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-ff6f61?style=flat-square) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) ![100% local](https://img.shields.io/badge/runs-100%25%20offline-2ea44f?style=flat-square)

**96% routing accuracy &nbsp;|&nbsp; 100% emergency recall &nbsp;|&nbsp; no data leaves the computer**

</div>

# HealthBot: intelligent health assistance and prevention chatbot

A health chatbot that runs **entirely on your own computer**: a local LLM (Llama 3.2 3B through Ollama), a **Retrieval Augmented Generation** pipeline over the NIH **MedQuAD** medical question set, and a Streamlit chat interface. It answers health questions with sources, refuses off topic questions, and **detects emergencies first**, pointing to the Tunisian emergency numbers (SAMU 190, Anti Poison Centre).

## How a message is handled

```
user message
   │
   ├─► 1. Emergency check (strong phrases, poisoning, "my + body part + symptom")  ──► emergency reply (SAMU 190)
   ├─► 2. Small talk (hello, thanks, bye)                                            ──► fixed reply
   ├─► 3. Triage by the LLM: NOW / SOON / INFO                                       ──► "see a doctor soon" reply
   ├─► 4. Topic check (is it really a health question?)                              ──► polite refusal
   ├─► 5. Query rewriting (typos, follow ups like "how is it treated?")
   ├─► 6. Retrieval: 8 chunks fetched from ChromaDB, best 4 kept with topic variety
   ├─► 7. Generation with safety rules (never diagnoses, checked and fixed if it does)
   └─► 8. Post processing + sources of the condition the answer is about
```

## Evaluation

Automatic evaluation on 40 test questions (84 runs) and an 18 question hold out set (54 runs), see [`results_v3/`](results_v3):

| Metric | Test set | Hold out |
|---|---|---|
| Routing accuracy | **96%** | **94%** |
| Emergency recall | **100%** | **100%** |
| Emergency precision | **100%** | 80% |
| Off topic refusals | 100% | 100% |

| Routing accuracy by category | v2 vs v3 |
|:---:|:---:|
| ![Routing](results_v3/routing_accuracy.png) | ![v2 vs v3](results_v3/v2_vs_v3.png) |

## Project structure

| File | Role |
|---|---|
| `app.py` | Streamlit chat interface (streaming answers, sources, emergency buttons) |
| `rag.py` | The brain: triage, topic check, query rewriting, retrieval, generation, safety post processing |
| `ingest.py` | Reads MedQuAD XML files, chunks them, embeds them with `nomic-embed-text` into ChromaDB |
| `evaluate.py` | Runs the test sets and computes routing, triage and retrieval metrics |
| `make_charts.py`, `compare_versions.py` | Charts and version comparison |
| `tests/` | Test questions, hold out set, demo conversation |

## Run it

1. Install [Ollama](https://ollama.com) and Python 3.10+.
2. Download the [MedQuAD dataset](https://github.com/abachaa/MedQuAD) into `data/MedQuAD/`.
3. Double click `setup.bat` (creates the environment and pulls `nomic-embed-text`), then run `ollama pull llama3.2:3b`.
4. Build the knowledge base once: `python ingest.py`.
5. Double click `start_healthbot.bat`.

> HealthBot gives general health information and never replaces a doctor.
