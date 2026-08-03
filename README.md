# GROVE — Code Release

Streaming hypergraph memory for long-horizon video understanding.
This release contains the **memory-construction** and **inference-time retrieval**
code for the five benchmarks reported in the paper. Ablation variants, result
files and evaluation scripts are not included.

## Layout

```
src/
  hypervideo/            # construction + retrieval (main package)
    extractors/          #   LLM extraction stages (moment / episode / pattern)
    index/               #   BM25 + dense indices
    retrieval/           #   cross-stratum traversal
    prompts/             #   captioning / segmentation / extraction prompts
    skills/              #   retrieval skill definitions
    modules/             #   async pipeline, entity id, audio cues, profiling
  videorag/              # upstream VideoRAG utilities (3rd-party, see its header)
```

## Entry points

### 1. Memory construction

One script per source domain. Each consumes a video stream and writes
`hypergraph.json` + `structured_perception.jsonl` + text indices to
`--working_dir`, checkpointing after every closed episode.

| Benchmark | Script |
|---|---|
| MM-Lifelong, EgoServe (EgoLife) | `hypervideo/egolife_hyper_processing.py` |
| EgoServe (HoloAssist) | `hypervideo/holoassist_hyper_processing.py` |
| EgoServe (CaptainCook4D) | `hypervideo/captaincook4d_hyper_processing.py` |
| OVO-Bench | `hypervideo/ovobench_hyper_processing.py` |
| StreamingBench | `hypervideo/streamingbench_hyper_processing.py` |
| ESTP-Bench | `hypervideo/estp_async_processing.py` |
| OVO forward track | `hypervideo/forward_hyper_processing.py` |

### 2. Inference

| Benchmark / track | Script |
|---|---|
| MM-Lifelong day | `hypervideo/sp_agentic_qa_u1.py` |
| MM-Lifelong week | `hypervideo/sp_agentic_qa_u2.py` |
| MM-Lifelong month | `hypervideo/sp_agentic_qa_month.py` |
| OVO-Bench real-time | `hypervideo/agentic_solver_merge4rt.py` |
| OVO-Bench backward | `hypervideo/agentic_solver_merge4.py` |
| OVO-Bench forward | `hypervideo/forward_hyper_retrieval.py` |
| StreamingBench real-time | `hypervideo/agentic_solver_sb3.py` |
| StreamingBench contextual / SQA / proactive | `hypervideo/streamingbench_json_eval.py` |
| ESTP-Bench single-query | `hypervideo/estp_streaming_inference.py` |
| ESTP-Bench conversational | `hypervideo/estp_cq_inference.py` |
| EgoServe (EgoLife) | `hypervideo/egoserve_service_engine_v4_clean.py` |
| EgoServe (HoloAssist) | `hypervideo/holoassist_service_inference_v10.py` |
| EgoServe (CaptainCook4D) | `hypervideo/captaincook4d_service_inference.py` |

## Setup

```bash
export PYTHONPATH=$(pwd)/src:$PYTHONPATH
export OPENAI_API_KEY=<your key>
export DATA_ROOT=<where the benchmark videos and annotations live>
```

Paths that pointed at the authors' machine have been replaced by
`${DATA_ROOT}` / `${GROVE_ROOT}` / `${GROVE_WORK}` placeholders; set them
or pass the corresponding CLI flags. No API keys are embedded in the code.

Local VLM captioning (used for some benchmarks) expects an OpenAI-compatible
endpoint; set `--vllm_base_url` on the construction scripts.

## Example

```bash
# build a memory
python -m hypervideo.egolife_hyper_processing \
    --video_dir  ${DATA_ROOT}/EgoLife/A1_JAKE \
    --working_dir ./memory/a1_jake \
    --window_seconds 30 --interval_seconds 5

# answer questions against it
python -m hypervideo.sp_agentic_qa_u1 \
    --mode day \
    --working_dir ./memory/a1_jake \
    --gt ${DATA_ROOT}/MM-Lifelong/day/test.json \
    --answer_model gpt-5.2 --max_rounds 8 --max_chapters 46 \
    --out_dir ./predictions/day
```

Key hyper-parameters (window length, sampling interval, moment density, pattern
consolidation, retrieval budgets) are documented in the supplementary material;
the defaults in the scripts match the reported runs unless a flag is passed.

## Notes

- `videorag/` is derived from an upstream project and keeps its own header.
- Construction is checkpointed: rerunning with the same `--working_dir` resumes
  after the last closed episode.
- Every LLM call is retried up to three times with exponential backoff and its
  output goes through a permissive JSON repair pass.
