"""
LLM Inference Pipeline
======================
Production-grade wrapper around HuggingFace causal-LM models.

Design notes
------------
- Left padding is used for batch generation. Right padding (the HuggingFace
  default) corrupts position embeddings: real tokens get assigned lower
  positions than they should, because pad tokens occupy the trailing positions
  the real tokens would otherwise hold. Left padding preserves the positional
  relationship between input tokens and their generated continuation.
- torch.inference_mode() is preferred over torch.no_grad() for inference: it
  disables autograd and version tracking, giving a small but free speed gain.
- Custom exception types carry diagnostic context that is absent from the
  underlying exception, so callers and log consumers can act without inspecting
  the full traceback.
"""

import logging
from dataclasses import dataclass, field

import torch
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)

_TEMPERATURE_MIN = 0.1
_TEMPERATURE_MAX = 2.0

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ModelLoadError(Exception):
    """Raised when the model or tokenizer cannot be initialised."""


class InferenceError(Exception):
    """Raised when tokenization, generation, or decoding fails."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    """
    All tuneable parameters for :class:`LLMInferencePipeline`.
    """

    model_name: str = "distilgpt2"
    max_new_tokens: int = 200
    max_input_tokens: int = 512
    batch_size: int = 8
    temperature: float = 0.7
    top_p: float = 0.9
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {self.max_new_tokens}")
        if self.max_input_tokens <= 0:
            raise ValueError(f"max_input_tokens must be positive, got {self.max_input_tokens}")
        if self.temperature < _TEMPERATURE_MIN or self.temperature > _TEMPERATURE_MAX:
            logger.warning(
                "temperature=%.2f outside recommended range [0.1, 2.0]; "
                "generation may be unstable or repetitive.",
                self.temperature,
            )
        if self.device not in ("cpu", "cuda") and not self.device.startswith("cuda:"):
            raise ValueError(
                f"Invalid device '{self.device}'. Expected 'cpu', 'cuda', or 'cuda:N'."
            )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class LLMInferencePipeline:
    """
    Wraps a HuggingFace causal-LM model for single and batch text generation.

    Parameters
    ----------
    config:
        Pipeline configuration. Defaults to :class:`PipelineConfig` with
        sensible values.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizerBase | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_model(self) -> None:
        """
        Download (or load from cache) the tokenizer and model weights.

        Raises
        ------
        ModelLoadError
            If the model identifier is invalid, the network is unavailable,
            or the device cannot accommodate the model.
        """
        cfg = self.config
        logger.info("Loading '%s' on device '%s' …", cfg.model_name, cfg.device)

        try:
            tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, use_fast=True)
        except OSError as exc:
            raise ModelLoadError(
                f"Tokenizer not found for '{cfg.model_name}'. "
                "Verify the model name or check your network connection."
            ) from exc

        # Left padding is required for correct causal-LM batch generation.
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        try:
            model = AutoModelForCausalLM.from_pretrained(cfg.model_name)
            model.to(cfg.device)
            model.eval()
        except OSError as exc:
            raise ModelLoadError(
                f"Model weights not found for '{cfg.model_name}'. "
                "Verify the model name or check your network connection."
            ) from exc
        except RuntimeError as exc:
            raise ModelLoadError(
                f"Failed to move '{cfg.model_name}' to device '{cfg.device}'. "
                "The model may be too large for the available memory."
            ) from exc

        self._tokenizer = tokenizer
        self._model = model
        logger.info("'%s' loaded successfully.", cfg.model_name)

    def prompt_model(self, prompt: str) -> str:
        """
        Run inference on a single prompt.

        Returns only the newly generated tokens; the input is never echoed.
        """
        self._ensure_loaded()
        return self._generate_single(prompt)

    def run_batch(self, prompts: list[str]) -> list[str]:
        """
        Run inference over a list of prompts with tqdm progress reporting.

        Prompts are processed in chunks of ``config.batch_size``, tokenized
        together with left-padding for correct causal-LM generation. CUDA OOM
        on any chunk triggers an automatic per-prompt fallback so the batch
        always completes.

        Parameters
        ----------
        prompts:
            Non-empty list of input strings.

        Returns
        -------
        list[str]
            Generated responses in the same order as the input.

        Raises
        ------
        ValueError
            If ``prompts`` is empty.
        InferenceError
            If generation fails on CPU fallback (i.e. the model cannot run
            even on a single prompt).
        """
        self._ensure_loaded()
        if not prompts:
            raise ValueError("'prompts' must contain at least one item.")

        cfg = self.config
        results: list[str] = []
        n_batches = (len(prompts) + cfg.batch_size - 1) // cfg.batch_size
        logger.info(
            "Starting batch inference: %d prompts, %d batch(es), batch_size=%d.",
            len(prompts),
            n_batches,
            cfg.batch_size,
        )

        for i in tqdm(range(0, len(prompts), cfg.batch_size), desc="Inference", unit="batch"):
            chunk = prompts[i : i + cfg.batch_size]
            results.extend(self._run_chunk(chunk, batch_index=i // cfg.batch_size))

        logger.info("Batch complete. %d / %d responses generated.", len(results), len(prompts))
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._model is None or self._tokenizer is None:
            raise RuntimeError(
                "Pipeline is not initialised. Call load_model() before inference."
            )

    def _tokenize_safe(
        self, text_or_list: str | list[str], context: str
    ) -> dict[str, torch.Tensor]:
        """Tokenize with error context wrapping."""
        cfg = self.config
        try:
            return self._tokenizer(
                text_or_list,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.max_input_tokens,
                padding=isinstance(text_or_list, list),
            )
        except Exception as exc:
            raise InferenceError(
                f"Tokenization failed for '{cfg.model_name}': {context}."
            ) from exc

    def _generate_safe(self, inputs: dict[str, torch.Tensor], context: str) -> torch.Tensor:
        """
        Run model generation, clearing the CUDA cache on OOM and re-raising so
        callers can implement their own recovery strategy.

        Raises
        ------
        torch.cuda.OutOfMemoryError
            Re-raised after clearing the cache so callers can implement
            their own fallback strategy.
        InferenceError
            On any other generation failure.
        """
        cfg = self.config
        try:
            with torch.inference_mode():
                return self._model.generate(
                    **inputs,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=True,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise
        except Exception as exc:
            raise InferenceError(
                f"Generation failed for '{cfg.model_name}': {context}."
            ) from exc

    def _decode_safe(self, token_ids: torch.Tensor, start_idx: int, context: str) -> str:
        """Decode with error context wrapping."""
        cfg = self.config
        try:
            return self._tokenizer.decode(token_ids[start_idx:], skip_special_tokens=True)
        except Exception as exc:
            raise InferenceError(f"Decoding failed for '{cfg.model_name}': {context}.") from exc

    def _run_chunk(self, chunk: list[str], *, batch_index: int) -> list[str]:
        """Attempt batched generation; fall back to sequential on CUDA OOM."""
        cfg = self.config

        inputs = self._tokenize_safe(
            chunk, context=f"batch {batch_index} with {len(chunk)} prompts"
        )
        inputs = {k: v.to(cfg.device) for k, v in inputs.items()}
        batch_input_length = inputs["input_ids"].shape[1]

        # Heuristic: if the padded length equals the limit, at least one
        # sequence was likely truncated. May false-positive if the longest
        # prompt is naturally exactly max_input_tokens tokens.
        if batch_input_length == cfg.max_input_tokens:
            logger.warning(
                "Batch %d truncated to %d tokens (batch size: %d).",
                batch_index,
                cfg.max_input_tokens,
                len(chunk),
            )

        try:
            output_ids = self._generate_safe(inputs, context=f"batch {batch_index}")
        except torch.cuda.OutOfMemoryError:
            logger.warning(
                "CUDA OOM on batch %d (%d prompts) — falling back to sequential inference.",
                batch_index,
                len(chunk),
            )
            return [self._generate_single(prompt) for prompt in chunk]

        return [
            self._decode_safe(
                output_ids[i], batch_input_length, context=f"batch {batch_index}, prompt {i}"
            )
            for i in range(len(output_ids))
        ]

    def _generate_single(self, prompt: str) -> str:
        """Tokenize, generate, and decode one prompt."""
        cfg = self.config

        inputs = self._tokenize_safe(prompt, context=f"prompt of {len(prompt)} characters")

        prompt_length = inputs["input_ids"].shape[1]
        # Heuristic: if the tokenized length equals max_input_tokens, the prompt
        # was likely truncated. This can false-positive if the prompt is naturally
        # exactly max_input_tokens tokens long. We accept this trade-off to avoid
        # the cost of a second tokenizer call without the length limit.
        if prompt_length == cfg.max_input_tokens:
            logger.warning(
                "Prompt truncated to %d tokens (original: %d chars).",
                cfg.max_input_tokens,
                len(prompt),
            )

        inputs = {k: v.to(cfg.device) for k, v in inputs.items()}

        try:
            output_ids = self._generate_safe(inputs, context="single prompt")
        except torch.cuda.OutOfMemoryError as exc:
            raise InferenceError(
                f"CUDA OOM while generating from '{cfg.model_name}' "
                f"on device '{cfg.device}' with {prompt_length} input tokens. "
                "Model too large for available memory. "
                "Try reducing max_new_tokens or max_input_tokens, or switch to CPU."
            ) from exc

        return self._decode_safe(output_ids[0], prompt_length, context="single prompt")
