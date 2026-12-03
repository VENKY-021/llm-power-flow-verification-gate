# Does a physics gate make LLM power-system engineering reliable?

Code, data and results of a controlled test of large language models (LLMs) doing power-system engineering work,
with and without solver tools and a physical verification gate. Every number below is read from the result files in
`results/`.

## What was tested

**E1: power-flow studies.** 48 randomised tasks on the pandapower IEEE 14-, 30-, 39- and 118-bus
systems (load scaling, line outages, added loads). Each task asks for six quantities (minimum voltage and its bus,
losses, most loaded line and its flow, number of voltage violations); a task is correct only when all six are within
tolerance. Workflows:

| Workflow | What the model gets |
|---|---|
| W1 | network data in the prompt, answer by reasoning |
| W2 | a Python/pandapower sandbox; execution errors returned |
| W3 | W2 + a physics and specification gate that re-solves the model's network and rejects inconsistent answers |
| W3c | W3, but the gate returns its own recomputed values when the model's network matches the task (verify-and-correct) |

**E2: electrical event, data error or cyber attack?** Synthetic PMU/SCADA snapshots on the IEEE 14- and 39-bus systems
(line and generator trips, meter and communication failures, false data injection, replay, falsified breaker status,
and a stealthy attack that no residual test can see), classified by a rule-based state-estimation detector (D1),
tuned machine-learning detectors and LLM workflows; plus the public Mississippi State/ORNL attack dataset.

**Models.** DeepSeek V4.1 Flash, GLM-5.3 Flash and Sarvam-105B (API, low reasoning effort), Qwen2.5 1.5B/3B/7B and
Llama 3.2 3B (local, Ollama, CPU). Temperature 0, fixed seeds.

## Key results

- **No model solved a power-flow task without tools** (W1: 0 % correct for every model).
- **With tools, large models are almost always right**: 98 % (DeepSeek), 100 %
  (GLM) and 98 % (Sarvam) of tasks fully correct in W2.
- **The gate made no mistakes**: 0 false rejections and 0 false acceptances over
  212 gated answers; it removed DeepSeek's single silent error.
- **Small models are mostly silently wrong with tools**: Qwen2.5-7B had 83 % silent errors in
  W2, mostly a line flow about twice the true value (it subtracted the two signed end flows). The gate turned these
  into escalations; the verify-and-correct gate gave 71 % correct with no silent error.
- **E2: the evidence, not the LLM, decides.** Rule-based state estimation: macro-F1 0.85. Large LLMs with
  the state-estimation outputs: 0.86 (DeepSeek), 0.84 (Sarvam); with raw measurements
  only: 0.64 and 0.37. With D1's rules and four examples all three large models reached
  0.85.
- **Public dataset**: without a network model, a tuned random forest reached macro-F1 0.60 and the LLMs were
  below chance, labelling almost every record as normal (macro-F1 0.20-0.23).
- **Cost**: all API runs together cost 338 Indian rupees including tax.

Limits: synthetic steady-state tasks; static snapshots; small models run on subsets for CPU time; hosted models
change over time (identifiers and dates are in the result files).

## Repository layout

```
scripts/   task generation, workflows, gate, detectors, analysis (Python 3.13)
data/      E1 tasks, E2 records, 60-record sample of the public dataset, literature records (abstracts removed)
results/   every model reply and score (JSONL/JSON), API cost ledgers, summary files
```

Main entry points: `e1_tasks.py`, `e1_run2.py <model> <W2|W3> [A] [variant] [cases]`, `e1_run.py <model> W1`,
`e2_sim.py`, `e2_detect.py`, `e2_ml_tuned.py`, `e2_llm.py <model> <W1|W2|W3|W2K|W3K> case14`, `e2_msu_llm.py`,
`analyze_rev1.py` (all summary numbers), `get_msu.py` (downloads the public dataset).

## Reproduce

```
pip install pandapower==3.* numpy scipy scikit-learn xgboost openpyxl py7zr matplotlib
ollama pull qwen2.5:7b            # local models
export SARVAM_API_KEY=...         # API models (your own key; never commit it)
python scripts/analyze_rev1.py    # recomputes every summary number from results/
```

## Licence

MIT (code). The public attack dataset is distributed by its providers and is not redistributed here except for the
60-record sample used in the LLM test.
