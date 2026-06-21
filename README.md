# llm-inference-toolkit

A lightweight, production-grade LLM inference pipeline built on HuggingFace Transformers.

Supports true parallel batch inference, structured prompt templating, and a full CLI — with consistent logging and clean error handling throughout.

---

## Features

- **`LLMInferencePipeline`** — load any causal-LM from HuggingFace; run single or batched inference with automatic GPU/CPU selection and OOM fallback
- **`PromptTemplateManager`** — fill structured prompt templates with runtime variables; includes four built-in templates (`summarize`, `translate`, `classify`, `qa`)
- **`cli_runner.py`** — run inference from the terminal with support for file input and template application; only single-placeholder templates (`summarize`, `classify`) are supported via CLI — multi-variable templates (`translate`, `qa`) must be used via the Python API
- Custom exception types (`ModelLoadError`, `InferenceError`, `TemplateFillError`) for clean error handling at every layer

---

## Setup

### With uv (recommended)

```bash
git clone https://github.com/akmaral-yes/llm-inference-toolkit
cd llm-inference-toolkit
uv sync
```

### With pip

```bash
git clone https://github.com/akmaral-yes/llm-inference-toolkit
cd llm-inference-toolkit
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Usage

### Single prompt

```bash
python cli_runner.py distilgpt2 --prompt "The future of AI in public administration"
```

### File input

Multiple prompts are processed automatically in batches. Use `--batch-size` to
control how many prompts are processed in a single forward pass (default: 8).

```bash
python cli_runner.py distilgpt2 --file prompts.txt
python cli_runner.py distilgpt2 --file prompts.txt --batch-size 4
```

### Apply a built-in template

Only `summarize` and `classify` work via `--template` — both have a single
placeholder. `translate` and `qa` require multiple variables and must be used
via the Python API.

```bash
python cli_runner.py distilgpt2 --prompt "Inflation is rising." --template summarize
python cli_runner.py distilgpt2 --prompt "I love this product." --template classify
```

### Apply a custom single-placeholder template

```bash
python cli_runner.py distilgpt2 \
  --prompt "neural networks" \
  --template "Explain {input_text} in simple terms:"
```

### Save output to file

```bash
python cli_runner.py distilgpt2 --file prompts.txt --output results.txt
```

Note: `--output` fails if the file already exists to prevent accidental overwrites.

### Limit output tokens / force device

```bash
python cli_runner.py distilgpt2 --prompt "Hello" --max-new-tokens 50 --device cpu
```

---

## Python API

```python
from base_pipeline import LLMInferencePipeline, PipelineConfig
from prompt_templates import PromptTemplateManager

# Configure and load
cfg = PipelineConfig(model_name="distilgpt2", max_new_tokens=100, device="cpu")
pipeline = LLMInferencePipeline(cfg)
pipeline.load_model()

# Single inference
print(pipeline.prompt_model("Once upon a time"))

# Batch inference — tokenized in parallel, OOM-safe
results = pipeline.run_batch(["First prompt", "Second prompt", "Third prompt"])

# Single-placeholder template
manager = PromptTemplateManager("Summarize the following:\n{input_text}")
prompt = manager.generate(input_text="The economy is growing steadily.")
print(pipeline.prompt_model(prompt))

# Multi-variable templates (Python API only)
from prompt_templates import TEMPLATES

prompt = TEMPLATES["translate"].generate(
    target_language="German",
    input_text="The sky is blue.",
)
print(pipeline.prompt_model(prompt))

prompt = TEMPLATES["qa"].generate(
    context="Basel-Stadt is a canton in Switzerland.",
    question="Where is Basel-Stadt?",
)
print(pipeline.prompt_model(prompt))
```

---

## Running Tests

Tests are split by module. `test_prompt_templates.py` has no heavy dependencies
and runs in under a second. `test_base_pipeline.py` uses mocked torch objects —
no model download or GPU required.

```bash
# with uv
uv run pytest tests/ -v --cov=. --cov-report=term-missing

# with pip
pytest tests/ -v --cov=. --cov-report=term-missing
```

---

## Project Structure

```
llm-inference-toolkit/
├── base_pipeline.py          # PipelineConfig + LLMInferencePipeline
├── prompt_templates.py       # PromptTemplateManager + built-in templates
├── cli_runner.py             # argparse CLI entry point
├── tests/
│   ├── test_base_pipeline.py     # pipeline tests (mocked, no download)
│   └── test_prompt_templates.py  # template tests (pure Python)
├── pyproject.toml
└── README.md
```

---

## Design notes

- **Left padding** is used for batch generation. HuggingFace defaults to right
  padding, which corrupts position embeddings: real tokens get assigned lower
  positions than they should, because pad tokens occupy the trailing positions
  they would otherwise hold. Left padding preserves the positional relationship
  between input tokens and their generated continuation.
- **`torch.inference_mode()`** is used instead of `torch.no_grad()` — it
  additionally disables version tracking for a small free speed gain.
- **`PipelineConfig`** separates configuration from pipeline logic, making it
  trivial to serialise, log, or override in tests.
- Default model is `distilgpt2` (~350 MB). Any HuggingFace causal-LM works.
- CUDA OOM during batch automatically falls back to sequential single-prompt
  inference so the batch always completes.
- Only newly generated tokens are returned; the input prompt is never echoed.