"""
Tests for base_pipeline.py.

Model weights are never downloaded: HuggingFace tokenizer/model loading is
fully mocked so the suite runs instantly in CI with no network or GPU.
"""

import logging

import pytest
import torch
from transformers import PreTrainedTokenizerBase

from base_pipeline import (
    InferenceError,
    LLMInferencePipeline,
    ModelLoadError,
    PipelineConfig,
)

# ---------------------------------------------------------------------------
# Test constants
# ---------------------------------------------------------------------------

SEQ_LEN = 5  # input sequence length used in make_batch
OUTPUT_LEN = 15  # total output length returned by mocked generate
# (SEQ_LEN input tokens + max_new_tokens=10 new tokens)
NEW_TOKENS = OUTPUT_LEN - SEQ_LEN  # expected number of decoded tokens

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakeBatch(dict):
    """
    Minimal BatchEncoding-like object.

    Inherits from dict so it supports .items() like a real BatchEncoding.
    Note: .to() is intentionally omitted — _run_chunk and _generate_single
    call .to() on individual tensor values, not on the batch object itself.
    """


def make_batch(batch_size: int, seq_len: int = SEQ_LEN) -> FakeBatch:
    return FakeBatch(
        {
            "input_ids": torch.zeros((batch_size, seq_len), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, seq_len), dtype=torch.long),
        }
    )


def dynamic_tokenizer(text_or_list, **kwargs) -> FakeBatch:  # noqa: ARG001
    """
    Returns a FakeBatch sized to match the actual input (list or single string).

    The **kwargs parameter is required to accept tokenizer kwargs like
    return_tensors, truncation, max_length, padding from the caller,
    even though this mock doesn't use them.
    """
    batch_size = len(text_or_list) if isinstance(text_or_list, list) else 1
    return make_batch(batch_size)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def config() -> PipelineConfig:
    return PipelineConfig(
        model_name="distilgpt2",
        device="cpu",
        max_new_tokens=NEW_TOKENS,
    )


@pytest.fixture()
def loaded_pipeline(config: PipelineConfig, mocker) -> LLMInferencePipeline:
    """
    Pipeline with mocked tokenizer/model — no weights downloaded.

    Mocks are created with create_autospec so calls to non-existent methods
    raise AttributeError immediately, catching incorrect mock setup early.
    Mocks are injected into private attributes, which couples these tests to
    attribute names but is the standard pattern for weight-free inference tests.
    """
    pipeline = LLMInferencePipeline(config)

    tokenizer = mocker.create_autospec(PreTrainedTokenizerBase, instance=True)
    tokenizer.pad_token = "<pad>"
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = 1
    tokenizer.padding_side = "left"
    tokenizer.return_value = make_batch(batch_size=1)
    tokenizer.decode.return_value = "generated text"

    # MagicMock used instead of create_autospec: PreTrainedModel assigns many
    # attributes dynamically in __init__ that are invisible at class definition
    # time, making autospec introspection unreliable.
    model = mocker.MagicMock()
    model.generate.return_value = torch.zeros((1, OUTPUT_LEN), dtype=torch.long)

    pipeline._tokenizer = tokenizer
    pipeline._model = model
    return pipeline


# ---------------------------------------------------------------------------
# PipelineConfig
# ---------------------------------------------------------------------------


class TestPipelineConfig:
    def test_defaults(self):
        cfg = PipelineConfig()

        assert cfg.model_name == "distilgpt2"
        assert cfg.max_new_tokens == 200
        assert cfg.max_input_tokens == 512
        assert cfg.batch_size == 8
        assert cfg.temperature == 0.7
        assert cfg.top_p == 0.9
        assert cfg.device in ("cpu", "cuda")

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("batch_size", 0),
            ("max_new_tokens", 0),
            ("max_input_tokens", 0),
        ],
    )
    def test_non_positive_values_raise(self, field, value):
        with pytest.raises(ValueError):
            PipelineConfig(**{field: value})

    def test_invalid_device_raises(self):
        with pytest.raises(ValueError, match="Invalid device"):
            PipelineConfig(device="gpu")

    def test_device_defaults_to_cpu_when_no_cuda(self):
        if torch.cuda.is_available():
            pytest.skip("CUDA present; CPU-default test skipped.")
        assert PipelineConfig().device == "cpu"

    def test_temperature_out_of_range_logs_warning(self, caplog):
        with caplog.at_level(logging.WARNING, logger="base_pipeline"):
            PipelineConfig(temperature=5.0)

        assert any(
            "temperature" in r.message.lower() and r.levelno == logging.WARNING
            for r in caplog.records
        )


# ---------------------------------------------------------------------------
# load_model
# ---------------------------------------------------------------------------


class TestLLMInferencePipelineLoadModel:
    @pytest.fixture
    def default_config(self) -> PipelineConfig:
        """Centralized configuration for consistent testing."""
        return PipelineConfig(model_name="distilgpt2", device="cpu")

    @pytest.fixture
    def mock_components(self, mocker):
        """Helper fixture to generate high-fidelity, weight-free components."""
        tokenizer = mocker.create_autospec(PreTrainedTokenizerBase, instance=True)
        # FORCE default states to prove the pipeline changes them later
        tokenizer.padding_side = "right"
        tokenizer.pad_token = None
        tokenizer.eos_token = "<eos>"

        model = mocker.MagicMock()
        return tokenizer, model

    def test_load_model_sets_components(self, default_config, mock_components, mocker):
        pipeline = LLMInferencePipeline(default_config)
        tokenizer, model = mock_components
        tokenizer.pad_token = "<eos>"  # Scenario where pad token already exists

        mock_tokenizer_factory = mocker.patch(
            "base_pipeline.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        )
        mock_model_factory = mocker.patch(
            "base_pipeline.AutoModelForCausalLM.from_pretrained",
            return_value=model,
        )

        pipeline.load_model()

        mock_tokenizer_factory.assert_called_once_with("distilgpt2", use_fast=True)
        mock_model_factory.assert_called_once_with("distilgpt2")

        assert pipeline._tokenizer is tokenizer
        assert pipeline._model is model
        # Left padding is critical for correct causal-LM batch generation.
        assert tokenizer.padding_side == "left"

    def test_load_model_sets_pad_token_if_missing(
        self, default_config, mock_components, mocker
    ):
        pipeline = LLMInferencePipeline(default_config)
        tokenizer, model = mock_components
        # Explicitly simulates open-source models (like GPT-2) that lack a default pad token
        tokenizer.pad_token = None

        mocker.patch(
            "base_pipeline.AutoTokenizer.from_pretrained",
            return_value=tokenizer,
        )
        mocker.patch(
            "base_pipeline.AutoModelForCausalLM.from_pretrained",
            return_value=model,
        )

        pipeline.load_model()

        assert tokenizer.pad_token == tokenizer.eos_token

    def test_invalid_model_name_raises_model_load_error(self, mocker):
        pipeline = LLMInferencePipeline(PipelineConfig(model_name="does-not-exist"))
        # Guard rails: Patch BOTH entry points to guarantee zero external network requests
        mocker.patch("base_pipeline.AutoTokenizer.from_pretrained", side_effect=OSError)
        mocker.patch("base_pipeline.AutoModelForCausalLM.from_pretrained", side_effect=OSError)

        with pytest.raises(ModelLoadError, match="Tokenizer not found"):
            pipeline.load_model()

    def test_prompt_before_load_raises(self, config):
        pipeline = LLMInferencePipeline(config)

        with pytest.raises(RuntimeError, match="not initialised"):
            pipeline.prompt_model("hello")

    def test_batch_before_load_raises(self, config):
        pipeline = LLMInferencePipeline(config)

        with pytest.raises(RuntimeError, match="not initialised"):
            pipeline.run_batch(["hello"])


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


class TestPipelineInference:
    def test_prompt_model_returns_string(self, loaded_pipeline):
        assert isinstance(loaded_pipeline.prompt_model("Hello"), str)

    def test_prompt_model_only_decodes_new_tokens(self, loaded_pipeline):
        """Output tensor must be sliced to new tokens before decoding."""
        loaded_pipeline.prompt_model("Hello")
        decoded_tensor = loaded_pipeline._tokenizer.decode.call_args.args[0]
        # inputs["input_ids"] has shape (1, SEQ_LEN); output_ids has shape (1, OUTPUT_LEN);
        # new tokens = NEW_TOKENS
        assert decoded_tensor.shape[0] == NEW_TOKENS

    def test_run_batch_decodes_new_tokens_only(self, loaded_pipeline):
        """Batch path must slice output to new tokens only, avoiding off-by-one errors.

        With batch_input_length=SEQ_LEN and output_ids.shape=(2, OUTPUT_LEN),
        decode() should receive tensors of shape (NEW_TOKENS,), not (OUTPUT_LEN,).
        """
        decoded_tensors = []

        def capture_decode(tensor, **kwargs):  # noqa: ARG001
            decoded_tensors.append(tensor)
            return "result"

        loaded_pipeline._tokenizer.decode.side_effect = capture_decode
        loaded_pipeline._tokenizer.return_value = make_batch(batch_size=2)
        loaded_pipeline._model.generate.return_value = torch.zeros(
            (2, OUTPUT_LEN), dtype=torch.long
        )

        loaded_pipeline.run_batch(["a", "b"])

        # Verify each decoded tensor has exactly NEW_TOKENS, not OUTPUT_LEN or SEQ_LEN
        assert all(t.shape[0] == NEW_TOKENS for t in decoded_tensors)
        assert all(t.shape[0] != OUTPUT_LEN for t in decoded_tensors)
        assert all(t.shape[0] != SEQ_LEN for t in decoded_tensors)

    def test_generate_receives_expected_sampling_args(self, loaded_pipeline):
        """Generation kwargs must reflect PipelineConfig values, not hardcoded constants."""
        loaded_pipeline.prompt_model("Hello")
        kwargs = loaded_pipeline._model.generate.call_args.kwargs

        assert kwargs["max_new_tokens"] == loaded_pipeline.config.max_new_tokens
        assert kwargs["temperature"] == loaded_pipeline.config.temperature
        assert kwargs["top_p"] == loaded_pipeline.config.top_p
        assert kwargs["do_sample"] is True

    def test_run_batch_returns_one_result_per_prompt(self, loaded_pipeline):
        """Guarantees output cardinality matches the incoming prompt density exactly."""
        prompts = ["a", "b", "c"]
        loaded_pipeline._tokenizer.return_value = make_batch(batch_size=3)
        loaded_pipeline._model.generate.return_value = torch.zeros(
            (3, OUTPUT_LEN), dtype=torch.long
        )

        results = loaded_pipeline.run_batch(prompts)

        assert len(results) == len(prompts)

    def test_run_batch_preserves_order(self, loaded_pipeline):
        """Results must appear in the same order as input prompts across batch boundaries."""
        prompts = [f"prompt-{i}" for i in range(20)]

        loaded_pipeline._tokenizer.decode.side_effect = [f"result-{i}" for i in range(20)]
        loaded_pipeline._tokenizer.side_effect = dynamic_tokenizer
        loaded_pipeline._model.generate.side_effect = lambda **kwargs: torch.zeros(
            (kwargs["input_ids"].shape[0], OUTPUT_LEN), dtype=torch.long
        )

        results = loaded_pipeline.run_batch(prompts)

        assert results == [f"result-{i}" for i in range(20)]

    def test_run_batch_empty_raises(self, loaded_pipeline):
        with pytest.raises(ValueError, match="at least one"):
            loaded_pipeline.run_batch([])

    def test_run_batch_oom_falls_back_to_sequential(self, loaded_pipeline, caplog):
        """On CUDA OOM the batch falls back to sequential and all results are returned."""
        loaded_pipeline.config.batch_size = 2

        call_count = 0

        def generate_side_effect(**kwargs):  # noqa: ARG001
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise torch.cuda.OutOfMemoryError()
            return torch.zeros((1, OUTPUT_LEN), dtype=torch.long)

        loaded_pipeline._model.generate.side_effect = generate_side_effect
        loaded_pipeline._tokenizer.side_effect = dynamic_tokenizer

        with caplog.at_level(logging.WARNING, logger="base_pipeline"):
            results = loaded_pipeline.run_batch(["a", "b"])

        # Verify fallback was triggered
        assert "falling back to sequential" in caplog.text.lower()
        assert len(results) == 2
        # 1 batch call (OOM) + 2 sequential fallback calls (one per prompt) = 3 total
        assert call_count == 3

    def test_run_batch_oom_both_batch_and_sequential_fail(self, loaded_pipeline):
        """If batch OOMs and fallback also OOMs, should raise InferenceError."""
        loaded_pipeline.config.batch_size = 2

        # All calls to generate() fail with OOM
        loaded_pipeline._model.generate.side_effect = torch.cuda.OutOfMemoryError()
        loaded_pipeline._tokenizer.side_effect = dynamic_tokenizer

        with pytest.raises(InferenceError, match="CUDA OOM"):
            loaded_pipeline.run_batch(["a", "b"])

    def test_prompt_truncation_logs_warning(self, loaded_pipeline, caplog):
        """Single prompts that are truncated should log warning."""
        loaded_pipeline.config.max_input_tokens = SEQ_LEN
        loaded_pipeline._tokenizer.return_value = make_batch(batch_size=1)

        with caplog.at_level(logging.WARNING, logger="base_pipeline"):
            loaded_pipeline.prompt_model("hello")

        assert "truncated" in caplog.text.lower()

    def test_run_batch_truncation_logs_warning(self, loaded_pipeline, caplog):
        """Batch prompts that are truncated should log warning."""
        loaded_pipeline.config.max_input_tokens = SEQ_LEN
        loaded_pipeline._tokenizer.side_effect = dynamic_tokenizer
        loaded_pipeline._model.generate.return_value = torch.zeros(
            (2, OUTPUT_LEN), dtype=torch.long
        )

        with caplog.at_level(logging.WARNING, logger="base_pipeline"):
            loaded_pipeline.run_batch(["a" * 1000, "b" * 1000])

        assert "truncated" in caplog.text.lower()


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestPipelineErrors:
    def test_prompt_tokenization_failure_raises_inference_error(self, loaded_pipeline):
        """Single prompt tokenization failures should be caught and context-preserved."""
        loaded_pipeline._tokenizer.side_effect = RuntimeError("tokenizer crashed")

        with pytest.raises(InferenceError, match="Tokenization failed") as exc_info:
            loaded_pipeline.prompt_model("hello")

        # Verify exception chaining
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "tokenizer crashed" in str(exc_info.value.__cause__)

    def test_run_batch_tokenization_failure_raises_inference_error(self, loaded_pipeline):
        """Batch tokenization failures should be caught and context-preserved."""
        loaded_pipeline._tokenizer.side_effect = RuntimeError("batch tokenizer crashed")

        with pytest.raises(InferenceError, match="Tokenization failed") as exc_info:
            loaded_pipeline.run_batch(["a", "b"])

        # Verify exception chaining
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "batch tokenizer crashed" in str(exc_info.value.__cause__)

    def test_prompt_generation_failure_raises_inference_error(self, loaded_pipeline):
        """Generation failure during prompting should raise InferenceError."""
        loaded_pipeline._model.generate.side_effect = RuntimeError("generation crashed")

        with pytest.raises(InferenceError, match="Generation failed") as exc_info:
            loaded_pipeline.prompt_model("hello")

        # Verify exception chaining
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "generation crashed" in str(exc_info.value.__cause__)

    def test_run_batch_generation_failure_raises_inference_error(self, loaded_pipeline):
        """Generation failure during batch processing should raise InferenceError."""
        loaded_pipeline.config.batch_size = 2
        loaded_pipeline._tokenizer.side_effect = dynamic_tokenizer

        loaded_pipeline._model.generate.side_effect = RuntimeError("batch generation crashed")

        with pytest.raises(InferenceError, match="Generation failed") as exc_info:
            loaded_pipeline.run_batch(["a", "b"])

        # Verify exception chaining
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "batch generation crashed" in str(exc_info.value.__cause__)

    def test_prompt_decode_failure_raises_inference_error(self, loaded_pipeline):
        """Decode failure during prompting should raise InferenceError."""
        loaded_pipeline._tokenizer.decode.side_effect = RuntimeError("decode crashed")

        with pytest.raises(InferenceError, match="Decoding failed") as exc_info:
            loaded_pipeline.prompt_model("hello")

        # Verify root cause is preserved
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "decode crashed" in str(exc_info.value.__cause__)

    def test_run_batch_decode_failure_raises_inference_error(self, loaded_pipeline):
        """Decode failure during batch processing should raise InferenceError."""
        loaded_pipeline.config.batch_size = 2
        loaded_pipeline._tokenizer.side_effect = dynamic_tokenizer
        loaded_pipeline._model.generate.return_value = torch.zeros(
            (2, OUTPUT_LEN), dtype=torch.long
        )

        # Decode fails
        loaded_pipeline._tokenizer.decode.side_effect = RuntimeError("batch decode crashed")

        with pytest.raises(InferenceError, match="Decoding failed") as exc_info:
            loaded_pipeline.run_batch(["a", "b"])

        # Verify exception chaining
        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "batch decode crashed" in str(exc_info.value.__cause__)

    def test_cuda_oom_single_prompt_has_helpful_message(self, loaded_pipeline):
        """Single-prompt OOM error includes actionable suggestions."""
        loaded_pipeline._model.generate.side_effect = torch.cuda.OutOfMemoryError()

        with pytest.raises(InferenceError) as exc_info:
            loaded_pipeline.prompt_model("hello")

        error_msg = str(exc_info.value)
        assert "CUDA OOM" in error_msg
        assert "Model too large" in error_msg
        assert "max_new_tokens" in error_msg or "max_input_tokens" in error_msg
