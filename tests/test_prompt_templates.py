"""
Tests for prompt_templates.py.

No torch, no HuggingFace, no mocking required — pure Python, runs in milliseconds.
"""

import pytest

from prompt_templates import TEMPLATES, PromptTemplateManager, TemplateFillError


class TestPromptTemplateManager:

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def test_basic_fill(self):
        m = PromptTemplateManager("Translate to {target_language}: {input_text}")
        assert m.generate(target_language="French", input_text="Hello") == \
            "Translate to French: Hello"

    def test_empty_template_raises(self):
        with pytest.raises(ValueError):
            PromptTemplateManager("   ")

    def test_non_string_template_raises(self):
        with pytest.raises(ValueError):
            PromptTemplateManager(None)  # type: ignore[arg-type]

    def test_positional_placeholder_rejected(self):
        with pytest.raises(ValueError, match="Positional"):
            PromptTemplateManager("Hello {}")

    def test_numeric_placeholder_rejected(self):
        with pytest.raises(ValueError):
            PromptTemplateManager("Hello {0}")

    def test_attribute_placeholder_rejected(self):
        with pytest.raises(ValueError):
            PromptTemplateManager("Hello {obj.attr}")

    def test_subscript_placeholder_rejected(self):
        with pytest.raises(ValueError):
            PromptTemplateManager("Hello {person[0]}")

    def test_malformed_template_raises(self):
        with pytest.raises(ValueError, match="Malformed"):
            PromptTemplateManager("{unclosed")

    def test_format_conversion_rejected(self):
        with pytest.raises(ValueError, match="conversion"):
            PromptTemplateManager("Hello {name!r}")

    def test_format_specification_rejected(self):
        with pytest.raises(ValueError, match="specification"):
            PromptTemplateManager("Hello {name:>10}")

    def test_unicode_placeholder_rejected(self):
        """Placeholder names are restricted to ASCII identifiers by design."""
        with pytest.raises(ValueError):
            PromptTemplateManager("Hello {café}")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    def test_placeholders_property_order(self):
        """Placeholders are returned in order of first appearance."""
        m = PromptTemplateManager("{b} and {a}")
        assert m.placeholders == ("b", "a")

    def test_placeholders_deduplicated(self):
        """Repeated placeholders appear only once, at first position."""
        m = PromptTemplateManager("{name} and {name} again")
        assert m.placeholders == ("name",)

    def test_template_property(self):
        raw = "Hello {name}"
        assert PromptTemplateManager(raw).template == raw

    # ------------------------------------------------------------------
    # generate()
    # ------------------------------------------------------------------

    def test_missing_placeholder_raises(self):
        m = PromptTemplateManager("Hello {name}")
        with pytest.raises(TemplateFillError, match="Missing"):
            m.generate()

    def test_extra_kwarg_raises(self):
        m = PromptTemplateManager("Hello {name}")
        with pytest.raises(TemplateFillError, match="Unexpected"):
            m.generate(name="Alice", extra="oops")

    def test_none_value_coerced_to_string(self):
        m = PromptTemplateManager("Value: {val}")
        assert m.generate(val=None) == "Value: None"

    def test_int_value_coerced_to_string(self):
        m = PromptTemplateManager("Count: {n}")
        assert m.generate(n=42) == "Count: 42"

    def test_multiline_template(self):
        m = PromptTemplateManager("Context:\n{context}\n\nQuestion: {question}")
        result = m.generate(context="Sky is blue.", question="What colour?")
        assert "Sky is blue." in result
        assert "What colour?" in result

    def test_zero_placeholder_template(self):
        m = PromptTemplateManager("Hello world")
        assert m.generate() == "Hello world"

    # ------------------------------------------------------------------
    # Equality and hashing
    # ------------------------------------------------------------------

    def test_equal_templates(self):
        assert PromptTemplateManager("Hello {name}") == PromptTemplateManager("Hello {name}")

    def test_unequal_templates(self):
        assert PromptTemplateManager("Hello {name}") != PromptTemplateManager("Hi {name}")

    def test_hashable(self):
        t1 = PromptTemplateManager("Hello {name}")
        t2 = PromptTemplateManager("Hello {name}")
        assert len({t1, t2}) == 1

    # ------------------------------------------------------------------
    # repr
    # ------------------------------------------------------------------

    def test_repr_contains_class_name(self):
        assert "PromptTemplateManager" in repr(PromptTemplateManager("Hello {name}"))

    def test_repr_contains_preview(self):
        assert "Hello" in repr(PromptTemplateManager("Hello {name}"))

    # ------------------------------------------------------------------
    # Built-in templates
    # ------------------------------------------------------------------

    def test_all_builtin_templates_present(self):
        assert {"summarize", "translate", "classify", "qa"} <= TEMPLATES.keys()

    def test_summarize_template(self):
        result = TEMPLATES["summarize"].generate(input_text="Some text.")
        assert "Some text." in result

    def test_translate_template(self):
        result = TEMPLATES["translate"].generate(target_language="German", input_text="Hello")
        assert "German" in result and "Hello" in result

    def test_qa_template(self):
        result = TEMPLATES["qa"].generate(context="The sky is blue.", question="What colour?")
        assert "The sky is blue." in result
        assert "What colour?" in result

    def test_classify_template(self):
        result = TEMPLATES["classify"].generate(input_text="Great product!")
        assert "Great product!" in result

    def test_templates_immutable(self):
        """TEMPLATES is a MappingProxyType and should reject mutation."""
        with pytest.raises(TypeError):
            TEMPLATES["new"] = PromptTemplateManager("Hello {name}")  # type: ignore[index]
