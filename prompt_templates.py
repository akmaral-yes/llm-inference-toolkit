"""
Prompt Templates
================
Lightweight template system for constructing structured LLM prompts.

All templates use Python's ``str.format`` named-placeholder syntax.
Positional placeholders (``{}``) are intentionally unsupported: named
placeholders make prompts self-documenting and prevent silent mis-ordering.
"""

import logging
import re
import string
from collections.abc import Mapping
from types import MappingProxyType

logger = logging.getLogger(__name__)

_VALID_FIELD = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_FORMATTER = string.Formatter()


class TemplateFillError(ValueError):
    """
    Raised when a template cannot be filled.

    Inherits from ``ValueError`` so callers can catch it alongside other
    argument errors without importing this module's exception type.
    """


class PromptTemplateManager:
    """
    Fills a single named-placeholder template with runtime values.

    Parameters
    ----------
    template:
        A ``str.format``-style string with **named** placeholders only, e.g.
        ``"Translate to {target_language}:\\n{input_text}"``.

    Raises
    ------
    ValueError
        If ``template`` is empty or contains positional placeholders.

    Examples
    --------
    >>> m = PromptTemplateManager("Summarize:\\n{input_text}")
    >>> m.generate(input_text="The economy is growing.")
    'Summarize:\\nThe economy is growing.'
    """
    __slots__ = ("_template", "_placeholders", "_placeholders_set")

    def __init__(self, template: str) -> None:
        if not isinstance(template, str) or not template.strip():
            raise ValueError("template must be a non-empty string.")

        placeholders = self._parse_placeholders(template)

        if "" in placeholders:
            raise ValueError(
                "Positional placeholders ('{}') are not supported."
            )

        # Validate field names (no positional/indexed, no nested, must be valid identifiers)
        invalid_names = [p for p in placeholders if not _VALID_FIELD.fullmatch(p)]
        if invalid_names:
            raise ValueError(
                f"Unsupported placeholder syntax: {invalid_names}. "
                "Only simple named placeholders like '{variable_name}' are allowed. "
                "Numeric ('{0}'), subscript ('{person[0]}'), and attribute ('{obj.attr}') "
                "placeholders are not supported."
            )

        # Validate template syntax eagerly
        try:
            test_kwargs = dict.fromkeys(placeholders, "x")
            template.format(**test_kwargs)
        except ValueError as exc:
            raise ValueError(f"Invalid template syntax: {exc}") from exc

        self._template = template
        self._placeholders: tuple[str, ...] = tuple(dict.fromkeys(placeholders))
        self._placeholders_set: frozenset[str] = frozenset(self._placeholders)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def template(self) -> str:
        """The raw template string."""
        return self._template

    @property
    def placeholders(self) -> tuple[str, ...]:
        """Names of all placeholders in this template (in order of appearance)."""
        return self._placeholders

    def generate(self, **kwargs: object) -> str:
        """
        Render the template with the supplied values.

        All values are coerced to strings via ``str()``. This allows flexible
        input (``int``, ``Decimal``, ``datetime``, etc.) but means ``None``
        silently becomes the string ``"None"``. If strictness is needed, validate
        before calling ``generate()``.

        Raises
        ------
        TemplateFillError
            On missing or unexpected keyword arguments.
        """
        provided = frozenset(kwargs)
        missing = self._placeholders_set - provided
        extra = provided - self._placeholders_set

        if missing:
            raise TemplateFillError(
                f"Missing placeholder(s): {sorted(missing)}. "
                f"Required: {sorted(self._placeholders)}."
            )
        if extra:
            raise TemplateFillError(
                f"Unexpected argument(s): {sorted(extra)}. "
                f"Template only accepts: {sorted(self._placeholders)}."
            )

        str_kwargs = {k: str(v) for k, v in kwargs.items()}
        prompt = self._template.format(**str_kwargs)
        logger.debug("Rendered prompt (%d chars):\n%s", len(prompt), prompt)
        return prompt

    def __repr__(self) -> str:
        preview = self._template[:60].replace("\n", "\\n")
        suffix = "…" if len(self._template) > 60 else ""
        return f"{type(self).__name__}(template={preview + suffix!r})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PromptTemplateManager):
            return NotImplemented
        return self._template == other._template

    def __hash__(self) -> int:
        return hash(self._template)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_placeholders(template: str) -> list[str]:
        """
        Parse and return all field names from *template*.
        Deduplication is handled by the caller.

        Raises
        ------
        ValueError
            If the template string is malformed (e.g. unclosed ``{``),
            or if a placeholder uses a format conversion (``!r``, ``!s``, ``!a``)
            or a format specification (``{name:>10}``).
        """
        try:
            tokens = list(_FORMATTER.parse(template))
        except ValueError as exc:
            raise ValueError(f"Malformed template string: {exc}") from exc

        placeholders = []
        for _, field_name, format_spec, conversion in tokens:
            if field_name is None:
                continue
            if conversion is not None:
                raise ValueError(
                    "Format conversions (!r, !s, !a) are not supported."
                )
            if format_spec:
                raise ValueError(
                    "Format specifications are not supported."
                )
            placeholders.append(field_name)

        return placeholders


# ---------------------------------------------------------------------------
# Built-in templates
# ---------------------------------------------------------------------------

TEMPLATES: Mapping[str, PromptTemplateManager] = MappingProxyType({
    "summarize": PromptTemplateManager(
        "Summarize the following text in one paragraph:\n\n{input_text}"
    ),
    "translate": PromptTemplateManager(
        "Translate the following sentence to {target_language}:\n\n{input_text}"
    ),
    "classify": PromptTemplateManager(
        "Classify the sentiment of the following text as "
        "Positive, Neutral, or Negative:\n\n{input_text}"
    ),
    "qa": PromptTemplateManager(
        "Answer the following question based only on the provided context.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    ),
})

if __name__ == "__main__":
    manager = PromptTemplateManager(
        "Translate the following sentence to {target_language}:\n{input_text}"
    )
    print(manager.generate(target_language="French", input_text="Hello, world!"))
