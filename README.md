# DunphyBench: Toward Long-Horizon Embodied Decision-Making with Multimodal Memory Management

<p align="center">
  <a href="https://dunphy-bench.github.io"><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-1f8f84?style=for-the-badge&logo=googlechrome&logoColor=white"></a>
  <a href="https://huggingface.co/datasets/bx6d/dunphybench-eval"><img alt="Benchmark Data" src="https://img.shields.io/badge/Benchmark-Data-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black"></a>
  <a href="https://huggingface.co/datasets/bx6d/dunphybench-agent-runs"><img alt="Agent Traces" src="https://img.shields.io/badge/Agent-Traces-ffcc4d?style=for-the-badge&logo=huggingface&logoColor=black"></a>
</p>

![DunphyBench task and MeMento](docs/images/teaser.png)

**DunphyBench** casts long-horizon embodied decision-making as house selection. A user states R requirements. The agent
explores a pool of ProcTHOR houses in AI2-THOR, sees a first-person view and a minimap, and submits the one golden house
that meets all of them. The distractors come from one tier: easy, medium or hard (near misses). Requirements are
*explicit* (a stated constraint) or *implicit* (a lifestyle preference that implies a predicate). Defaults: R = 7,
M = 19 distractors, 60 steps per house across all visits, 1,200 per session. At a house's limit the harness moves the
agent to the next house with steps left.

![Benchmark construction](docs/images/benchmark_construction.png)

**MeMento** keeps one evidence-state token per requirement (unchecked, confirmed, excluded, doubtful) for every house the
agent has left, in the input space of the frozen VLM policy. It *selects* key frames, *integrates* them with the house's
log in a two-pass reading by the frozen VLM, and *organizes* the result into requirement-indexed tokens with an adapter.

![MeMento](docs/images/memento.png)

Metrics: **Accuracy**, **Fine-Grained Decision Accuracy** (Accuracy on the hard tier) and **Steps** per session.

## Layout

```
data/eval/            the eval package (download below): instances/, houses/, config/
data/test/            the test split as task_generation writes it
data/train/           MeMento training split
task_generation/      house features -> requirements and predicates -> distractor tiers -> validation
src/evaluation/       AI2-THOR harness: sessions, actions, rendering, agents, tools, MeMento client
src/memento/          MeMento (select, integrate, organize, memory service); baselines/: baselines and ablations
scripts/              experiment runner, summaries, vLLM server, MeMento training and services
docs/images/          figures from the paper
```

## Install

```bash
conda env create -f environment.yml && conda activate dunphy   # evaluation client (AI2-THOR 5.0, EGL GPU)
pip install -r requirements-api.txt                             # API models (Amazon Bedrock)
conda create -y -n dunphy-model python=3.10
conda run -n dunphy-model python -m pip install -r requirements-memento.txt
export MEMENTO_PY="$(conda run -n dunphy-model python -c 'import sys; print(sys.executable)')"
export VLLM_PY="$MEMENTO_PY"
```

Open-weight policies run on vLLM 0.32 (`scripts/serve_vllm.sh`). MeMento on Gemma-4 and Qwen3-VL uses the vLLM patch in
`scripts/patches/`.

## Data

```bash
huggingface-cli download --repo-type dataset bx6d/dunphybench-eval --local-dir data/eval
cp -r data/eval/instances/cache data/test/cache
```

[`dunphybench-eval`](https://huggingface.co/datasets/bx6d/dunphybench-eval) holds the test instances, the ProcTHOR-10K
houses they use, the simulator settings and a scorer. The harness reads it from `data/eval`; `--data-dir` selects
another copy. `data/train` houses load from ProcTHOR-10K through `prior`. The agent runs of the paper are in
[`dunphybench-agent-runs`](https://huggingface.co/datasets/bx6d/dunphybench-agent-runs).

## Generate tasks

```bash
cd task_generation
python 01_download_dataset.py                          # ProcTHOR-10K -> house features
python 02_design_tasks.py configs/example_small.json   # feasibility report of a design
python 03_generate_tasks.py configs/example_small.json # requirements, predicates, tiers, nested pools, validation
python -m taskgen.validate --data_dir ../data/test     # validate a dataset
```

`task_generation/README.md` describes the tracks, tiers and design options.

## Run evaluation

A single run: `python src/evaluation/run_eval.py --help`.

Each row of a paper table is one config of `scripts/run_experiment.py` (150 sessions: 25 instances x 2 tracks x 3 tiers).
`list` prints the configs, `init` queues the sessions, `run` executes them with persistent AI2-THOR workers, and
`scripts/summarize.py` prints Accuracy with a bootstrap interval, accuracy per tier, Fine-Grained Decision Accuracy and
Steps.

| paper | experiment | configs |
|---|---|---|
| Table 2, Fig. 3 (left), Fig. 4 | `grid`, per model | memory `mem-none`, `mem-text-w50`, `mem-multimodal-w50` x tools `none`, `sketchpad`, `retriever`, `both` |
| Fig. 3 (right) | `scaling` (Qwen3.8-27B) | the 12 grid configs on N ∈ {1, 3, 5} x M ∈ {4, 9, 19}; N1M19 is the grid |
| Fig. 5 | `window` (Qwen3.8-27B) | text and multimodal windows W ∈ {25, 75, 100, 150, 200} x 4 tool settings |
| Tables 3, 4 | `memento` | `memento`, `text_summary`, `whole_log`, `multimodal_retrieval`, `text_judgment_records`, `text_recent50`, `no_left_memory`, `oracle_states` |
| Fig. 7 | `memento` | `gist_tokens`, `generic_soft_tokens`, `vlm_judgment_words`, `lora_text_writer` (reference `memento_no_revisit`), `student_network` (reference `memento`) |

![Accuracy by tier and candidate-pool scaling](docs/images/results_tiers_scaling.png)

```bash
MODEL=Qwen/Qwen3.8-27B bash scripts/serve_vllm.sh 0 0.9          # replica 0 on GPU 0, port 8510
python scripts/run_experiment.py init grid --root results/grid_qwen38_27b --model Qwen/Qwen3.8-27B
python scripts/run_experiment.py run --root results/grid_qwen38_27b --ports 8510 --render-gpus 1 --workers 32
python scripts/summarize.py results/grid_qwen38_27b --pool        # Fine-Grained Acc. and Steps of Table 2
```

Explicit instances have 7N requirements; implicit ones have 7 (N1), 15-21 (N3) and 27-35 (N5), given by
`total_requirements`. Tier boundaries use 7N for both tracks. Each model gets its own results root; `summarize.py`
takes several roots at once.


## MeMento

The vLLM server runs in the model environment from Install.

```bash
export MEMENTO_BACKBONE=Qwen/Qwen3.8-27B
export MODEL="$MEMENTO_BACKBONE"
# 1. training trajectories on data/train
bash scripts/serve_vllm.sh 0 0.45
python scripts/run_experiment.py init collect --root results/memento_collect
python scripts/run_experiment.py run --root results/memento_collect --ports 8510 --render-gpus 1 --workers 32
# 2. selector, evidence-state targets, house readings, adapter (results/memento_train/)
TRAIN_GPU=2 EXTRACT_GPUS=2,3 bash scripts/memento_pipeline.sh
# 3. memory services, then the evaluation rows
bash scripts/memento_services.sh start memento 2
bash scripts/memento_services.sh start text_summary 3
python scripts/run_experiment.py init memento --root results/memento_eval --configs memento,oracle_states,text_summary
python scripts/run_experiment.py run --root results/memento_eval --ports 8510 --render-gpus 4 --workers 32
python scripts/summarize.py results/memento_eval --reference memento    # paired sign tests against MeMento
```

## License

`task_generation/` is under Apache 2.0. ProcTHOR-10K and AI2-THOR keep their own licenses.
