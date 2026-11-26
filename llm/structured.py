"""Mandatory LLM Safety Layer: Structured output parser with repair retries."""
import json
import re
from typing import Any, Dict, Optional, Type, TypeVar, List
from pydantic import BaseModel, ValidationError

from llm.base import LLMClient, Message, StructuredOutputError
from utils.logging_setup import logger

T = TypeVar("T", bound=BaseModel)

# ---------------------------------------------------------------------------
# JSON extraction helpers
# ---------------------------------------------------------------------------

def extract_json(raw: str) -> str:
    """Extract raw JSON substring from code fences or surrounding prose."""
    text = raw.strip()

    # 1. Look for ```json ... ``` blocks
    fence_pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    matches = re.findall(fence_pattern, text, re.IGNORECASE)
    if matches:
        for match in matches:
            cand = match.strip()
            if (cand.startswith("{") and cand.endswith("}")) or (cand.startswith("[") and cand.endswith("]")):
                return cand

    # 2. Look for outermost balanced { ... }
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        return text[first_brace : last_brace + 1]

    # 3. Look for outermost balanced [ ... ]
    first_bracket = text.find("[")
    last_bracket = text.rfind("]")
    if first_bracket != -1 and last_bracket != -1 and last_bracket > first_bracket:
        return text[first_bracket : last_bracket + 1]

    return text


def repair_json_string(raw: str) -> str:
    """
    Best-effort repair of common Ollama small-model JSON defects:
      - Trailing text / characters after the closing brace
      - Truncated output (missing closing braces / brackets)
      - Single-quoted strings
      - Unquoted keys
      - Python literals (True/False/None)
    Returns the repaired candidate string; callers should still validate.
    """
    text = raw.strip()

    # Replace Python literals with JSON equivalents
    text = re.sub(r'\bTrue\b', 'true', text)
    text = re.sub(r'\bFalse\b', 'false', text)
    text = re.sub(r'\bNone\b', 'null', text)

    # Convert single-quoted strings to double-quoted (simple cases)
    text = re.sub(r"(?<!\w)'([^'\\]*)'", r'"\1"', text)

    # Quote bare keys:  key: value  ->  "key": value
    text = re.sub(r'(?<!["\w])(\b[a-zA-Z_][a-zA-Z0-9_]*\b)\s*:', r'"\1":', text)

    # Strip trailing garbage after the last closing brace
    last_brace = text.rfind("}")
    if last_brace != -1:
        text = text[: last_brace + 1]

    # Attempt to close unclosed structures by counting delimiters
    open_braces = text.count("{") - text.count("}")
    open_brackets = text.count("[") - text.count("]")
    # Close inner brackets first, then outer braces
    text = text + ("]" * max(open_brackets, 0)) + ("}" * max(open_braces, 0))

    return text


# ---------------------------------------------------------------------------
# Schema-blob detection & coercion
# ---------------------------------------------------------------------------

def _is_json_schema_blob(obj: Dict[str, Any]) -> bool:
    """
    Return True when the parsed object looks like a JSON Schema definition
    (i.e. the model echoed the schema instead of filling it).
    Signatures: top-level keys like '$defs', 'properties', 'type', 'title'.
    """
    schema_keys = {"$defs", "properties", "required", "title", "type", "description", "allOf", "anyOf"}
    return bool(schema_keys.intersection(obj.keys())) and "agent_name" not in obj


def _extract_string_field(obj: Dict[str, Any], *candidate_keys: str) -> str:
    """Return the first non-empty string found under any of the candidate keys."""
    for key in candidate_keys:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        # Sometimes schema blobs nest the value under {"default": "..."} or {"description": "..."}
        if isinstance(val, dict):
            for sub_key in ("default", "description", "example", "title"):
                sub = val.get(sub_key)
                if isinstance(sub, str) and sub.strip():
                    return sub.strip()
    return ""


def _extract_list_field(obj: Dict[str, Any], *candidate_keys: str) -> List[str]:
    """Return the first non-empty list of strings found under any of the candidate keys."""
    for key in candidate_keys:
        val = obj.get(key)
        if isinstance(val, list):
            flat = [str(i) for i in val if i]
            if flat:
                return flat
        # Schema blob: {"items": {"type": "string"}} or {"default": [...]}
        if isinstance(val, dict):
            sub = val.get("default") or val.get("examples") or val.get("example")
            if isinstance(sub, list):
                return [str(i) for i in sub if i]
    return []


def _coerce_requirements(raw_obj: Dict[str, Any], brief_hint: str = "") -> Optional[Dict[str, Any]]:
    """
    When Ollama returns a JSON Schema blob or a Requirements object missing
    required fields, construct a valid Requirements payload from whatever
    information is available, using the original user brief as a fallback.
    Returns a dict ready for Requirements.model_validate(), or None if hopeless.
    """
    # If the LLM returned the schema's $defs sub-structure, unwrap it
    if "$defs" in raw_obj and "Requirements" in raw_obj.get("$defs", {}):
        raw_obj = raw_obj["$defs"]["Requirements"]

    # Walk nested 'properties' that schema blobs often contain
    props: Dict[str, Any] = raw_obj.get("properties", raw_obj)

    agent_name = _extract_string_field(props, "agent_name", "name", "title", "agent")
    purpose = _extract_string_field(props, "purpose", "description", "goal", "objective")

    if not agent_name:
        # Derive from brief: take first few words, strip non-alphanum
        words = re.findall(r"[A-Za-z0-9]+", brief_hint)[:6]
        agent_name = "_".join(words) if words else "ForgeAgent"

    if not purpose:
        # Trim brief to a reasonable length as the purpose
        purpose = brief_hint.strip()[:300] or "Domain-specific AI assistant."

    return {
        "agent_name": agent_name,
        "purpose": purpose,
        "audience": _extract_list_field(props, "audience"),
        "tone": _extract_string_field(props, "tone") or "professional",
        "scope": _extract_list_field(props, "scope"),
        "must_answer": _extract_list_field(props, "must_answer", "mustAnswer"),
        "must_refuse": _extract_list_field(props, "must_refuse", "mustRefuse"),
        "citation_required": bool(props.get("citation_required", True)),
        "required_capabilities": _extract_list_field(props, "required_capabilities", "capabilities"),
        "clarifications": [],
        "assumptions": _extract_list_field(props, "assumptions"),
    }


def _schema_aware_coerce(schema: Type[T], raw_obj: Dict[str, Any], brief_hint: str = "") -> Optional[T]:
    """
    Generic last-resort coercion: for Requirements specifically applies
    _coerce_requirements; for all other schemas attempts to pass the raw
    dict through model_validate ignoring extra fields.
    """
    from schemas.requirements import Requirements  # local import avoids circular deps

    if schema is Requirements or schema.__name__ == "Requirements":
        coerced = _coerce_requirements(raw_obj, brief_hint=brief_hint)
        if coerced:
            try:
                return schema.model_validate(coerced)  # type: ignore[return-value]
            except ValidationError as e:
                logger.warning(f"[WARNING] Coercion of Requirements still failed: {e}")
        return None

    # For other schemas: try passing the raw dict directly (may satisfy defaults)
    try:
        return schema.model_validate(raw_obj)  # type: ignore[return-value]
    except ValidationError:
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_structured(
    llm: LLMClient,
    schema: Type[T],
    system: str,
    user: str,
    max_retries: int = 2,
    temperature: float = 0.0,
) -> T:
    """
    Generate and validate a structured output conforming to the Pydantic schema.

    Repair pipeline (applied before each retry is consumed):
      1. extract_json  — strips fences and prose
      2. repair_json_string — fixes trailing chars, unclosed brackets, Python literals
      3. Standard model_validate_json
      4. If that fails and the payload looks like a JSON Schema blob,
         coerce it into a valid instance via _schema_aware_coerce
      5. Feed the validation error back to the model for self-repair (retry)

    Raises StructuredOutputError when all retries are exhausted.
    """
    schema_json = json.dumps(schema.model_json_schema(), indent=2)

    # Build a compact example from schema defaults to prime the model
    augmented_system = (
        f"{system}\n\n"
        f"CRITICAL INSTRUCTION: Return ONLY a valid JSON object matching the schema below.\n"
        f"Do NOT return the schema itself. Fill in real values for every field.\n"
        f"Do not include any explanation, preamble, or markdown outside the JSON object.\n"
        f"JSON SCHEMA:\n{schema_json}"
    )

    history: List[Message] = [
        Message(role="system", content=augmented_system),
        Message(role="user", content=user),
    ]

    last_error: str = ""

    for attempt in range(max_retries + 1):
        raw_response = llm.generate(history, temperature=temperature)

        # ── Layer 1: Extract JSON from fences / prose ──────────────────────
        extracted = extract_json(raw_response)

        # ── Layer 2: Repair common small-model JSON defects ────────────────
        repaired = repair_json_string(extracted)

        # ── Layer 3: Standard parse + validate ────────────────────────────
        parse_error: Optional[Exception] = None
        parsed_obj: Optional[Dict[str, Any]] = None

        for candidate in (repaired, extracted):  # try repaired first, then original
            try:
                parsed_obj = json.loads(candidate)
                break
            except json.JSONDecodeError:
                pass

        if parsed_obj is not None:
            # ── Layer 3a: Direct Pydantic validation ──────────────────────
            try:
                return schema.model_validate(parsed_obj)
            except ValidationError as e:
                parse_error = e
                last_error = f"ValidationError: {e}"

            # ── Layer 3b: Schema-blob / missing-field coercion ────────────
            if _is_json_schema_blob(parsed_obj) or parse_error is not None:
                coerced = _schema_aware_coerce(schema, parsed_obj, brief_hint=user)
                if coerced is not None:
                    logger.info(
                        f"[INFO] Structured output for {schema.__name__} recovered via "
                        f"coercion on attempt {attempt + 1}."
                    )
                    return coerced
        else:
            last_error = f"JSONDecodeError: could not parse response as JSON"

        logger.warning(
            f"[WARNING] Structured output attempt {attempt + 1}/{max_retries + 1} failed for "
            f"{schema.__name__}: {last_error[:200]}"
        )

        if attempt < max_retries:
            # Feed the error back to the model for self-repair
            history.append(Message(role="assistant", content=raw_response))
            history.append(
                Message(
                    role="user",
                    content=(
                        f"Your previous response failed validation:\n{last_error[:400]}\n\n"
                        f"Return ONLY the corrected JSON object (not the schema). "
                        f"Every field must have a real value, not a type description.\n"
                        f"Schema for reference:\n{schema_json}"
                    ),
                )
            )

    raise StructuredOutputError(
        f"Failed to generate valid {schema.__name__} after {max_retries + 1} attempts. "
        f"Last error: {last_error}"
    )

