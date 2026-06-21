"""
CLI Runner
==========
Command-line entry point for LLM inference.

Usage examples
--------------
Single prompt:
    python cli_runner.py distilgpt2 --prompt "Once upon a time"

File input, one prompt per line (automatically batched when the file contains multiple
prompts):
    python cli_runner.py distilgpt2 --file prompts.txt

Custom template:
    python cli_runner.py distilgpt2 --prompt "AI" --template "Explain {input_text} simply:"

Save output to file:
    python cli_runner.py distilgpt2 --file prompts.txt --output results.txt
"""

import argparse
import logging
import sys
from pathlib import Path

from base_pipeline import InferenceError, LLMInferencePipeline, ModelLoadError, PipelineConfig
from prompt_templates import TEMPLATES, PromptTemplateManager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CLIError(Exception):
    """
    User-facing error raised by helper functions.

    All CLIError instances are caught in main(), logged, and converted to
    sys.exit(1) — keeping helper functions testable without mocking sys.exit.
    """


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli_runner",
        description="Run LLM inference from the command line.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "model",
        help="HuggingFace model name or local path (e.g. distilgpt2).",
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--prompt", "-p",
        metavar="TEXT",
        help="A single prompt string.",
    )
    input_group.add_argument(
        "--file", "-f",
        metavar="PATH",
        help="Path to a .txt file; each non-empty line is one prompt.",
    )

    parser.add_argument(
        "--template", "-t",
        metavar="NAME_OR_STRING",
        help=(
            f"Built-in names: {list(TEMPLATES)}. "
            "Or pass a custom format string: 'Explain {input_text} simply'. "
            "Only single-placeholder templates are supported via --template. "
            "For multi-variable templates (e.g. 'qa'), use the Python API directly."
        ),
    )
    parser.add_argument(
        "--output", "-o",
        metavar="PATH",
        help=("Write generated outputs to this file (one per line). Fails if the file "
        "already exists."
        ),
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=200,
        metavar="N",
        help="Maximum tokens to generate per prompt (default: 200).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        metavar="N",
        help="Prompts per forward pass (default: 8).",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="Force a device. Auto-detects CUDA if not specified.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    return parser


# ---------------------------------------------------------------------------
# Helpers — raise CLIError on failure; never call sys.exit directly.
# ---------------------------------------------------------------------------

def read_prompts(path: str) -> list[str]:
    """Read non-empty lines from *path* and return them as a list of prompts."""
    file = Path(path)
    if not file.exists():
        raise CLIError(f"Input file not found: '{path}'.")
    if not file.is_file():
        raise CLIError(f"'{path}' is not a regular file.")

    prompts = [
        ln.rstrip()
        for ln in file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not prompts:
        raise CLIError(f"'{path}' contains no non-empty lines.")

    return prompts


def resolve_template(value: str) -> PromptTemplateManager:
    """Return a built-in template by name, or parse *value* as a template string."""
    if value in TEMPLATES:
        return TEMPLATES[value]
    try:
        return PromptTemplateManager(value)
    except ValueError as exc:
        raise CLIError(f"Invalid template string: {exc}") from exc


def apply_template(template: PromptTemplateManager, prompt: str) -> str:
    """
    Fill *template* using the raw *prompt* as the input value.

    - Zero placeholders: the prompt is ignored and the template is returned as-is.
    - One placeholder: the prompt is mapped to that placeholder regardless of its name.
    - Multiple placeholders: cause a CLIError.
    """
    if not template.placeholders:
        logger.warning("Template has no placeholders; raw prompt ignored.")
        return template.generate()

    if len(template.placeholders) == 1:
        (key,) = template.placeholders
        return template.generate(**{key: prompt})

    raise CLIError(
        f"Template has {len(template.placeholders)} placeholders "
        f"({', '.join(template.placeholders)}) but the CLI can only supply one value. "
        "Use a single-placeholder template, or call the Python API directly "
        "for multi-variable templates."
    )


def write_output(results: list[str], path: str) -> None:
    """
    Write *results* to *path*, one result per line.

    Raises CLIError if the file already exists to prevent accidental overwrites.
    """
    try:
        with open(path, "x", encoding="utf-8") as f:
            for result in results:
                f.write(result + "\n")
    except FileExistsError:
        raise CLIError(
            f"Output file already exists: '{path}'. "
            "Remove it or specify a different path."
        ) from None
    except OSError as exc:
        raise CLIError(f"Failed to write output to '{path}'.") from exc

    logger.info("Output written to '%s'.", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        raw_prompts = read_prompts(args.file) if args.file else [args.prompt]
        if args.template:
            template = resolve_template(args.template)
            prompts = [apply_template(template, p) for p in raw_prompts]
        else:
            prompts = raw_prompts
    except CLIError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    # PipelineConfig.device has a default_factory, so we only pass it when
    # explicitly set — passing None would fail __post_init__ validation.
    device_kwargs: dict[str, str] = {}
    if args.device:
        device_kwargs["device"] = args.device

    cfg = PipelineConfig(
        model_name=args.model,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        **device_kwargs,
    )
    pipeline = LLMInferencePipeline(cfg)

    try:
        pipeline.load_model()
    except ModelLoadError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    try:
        results = (
            pipeline.run_batch(prompts)
            if len(prompts) > 1
            else [pipeline.prompt_model(prompts[0])]
        )
    except InferenceError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    if args.output:
        try:
            write_output(results, args.output)
        except CLIError as exc:
            logger.error("%s", exc)
            sys.exit(1)

    for i, (prompt, result) in enumerate(zip(prompts, results), start=1):
        if len(results) > 1:
            print(f"\n── Prompt {i} ──")
            print(f"  IN : {prompt[:80]}{'…' if len(prompt) > 80 else ''}")
        print("  OUT:")
        print(result)


if __name__ == "__main__":
    main()
