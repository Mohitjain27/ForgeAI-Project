"""Tests for structured output generator with FakeLLM."""
from typing import List, Optional
import pytest
from pydantic import BaseModel

from llm.base import LLMClient, Message, StructuredOutputError
from llm.structured import generate_structured, extract_json

class FakeLLM(LLMClient):
    """Predictable FakeLLM for deterministic testing."""

    def __init__(self, canned_responses: List[str]):
        self.canned_responses = list(canned_responses)
        self.call_history: List[List[Message]] = []

    def generate(self, messages: List[Message], temperature: float = 0.0, max_tokens: int = 2048) -> str:
        self.call_history.append(messages)
        if self.canned_responses:
            return self.canned_responses.pop(0)
        return "{}"

    def is_available(self) -> bool:
        return True

    def check_model_available(self, model: Optional[str] = None) -> bool:
        return True

class DemoUser(BaseModel):
    name: str
    age: int
    tags: List[str]

def test_extract_json():
    # Markdown json fence
    raw1 = 'Here is the response:\n```json\n{"name": "Alice", "age": 30, "tags": ["admin"]}\n```\nHope that helps!'
    assert extract_json(raw1) == '{"name": "Alice", "age": 30, "tags": ["admin"]}'

    # Markdown fence without language
    raw2 = 'Output:\n```\n{"name": "Bob", "age": 25, "tags": []}\n```'
    assert extract_json(raw2) == '{"name": "Bob", "age": 25, "tags": []}'

    # Surrounding prose without fences
    raw3 = 'Sure! {"name": "Charlie", "age": 40, "tags": ["dev"]} - end of JSON'
    assert extract_json(raw3) == '{"name": "Charlie", "age": 40, "tags": ["dev"]}'

def test_structured_first_try_success():
    fake = FakeLLM([
        '```json\n{"name": "Alice", "age": 30, "tags": ["a", "b"]}\n```'
    ])
    result = generate_structured(
        llm=fake,
        schema=DemoUser,
        system="System prompt",
        user="Generate Alice",
    )
    assert isinstance(result, DemoUser)
    assert result.name == "Alice"
    assert result.age == 30
    assert len(fake.call_history) == 1

def test_structured_repair_retry_success():
    # First response is invalid (missing 'age'), second response is corrected
    fake = FakeLLM([
        '{"name": "Bob", "tags": []}',  # Missing required 'age'
        '```json\n{"name": "Bob", "age": 28, "tags": []}\n```',
    ])
    result = generate_structured(
        llm=fake,
        schema=DemoUser,
        system="System prompt",
        user="Generate Bob",
        max_retries=2,
    )
    assert isinstance(result, DemoUser)
    assert result.name == "Bob"
    assert result.age == 28
    assert len(fake.call_history) == 2
    # Verify the second call contains the repair prompt with the error details
    second_call_messages = fake.call_history[1]
    assert any("validation with the following error" in m.content for m in second_call_messages)

def test_structured_gives_up_after_budget():
    # All responses are invalid
    fake = FakeLLM([
        'Not even json at all',
        '{"name": "Malformed',
        '{"only_name": "Dave"}',
    ])
    with pytest.raises(StructuredOutputError) as exc:
        generate_structured(
            llm=fake,
            schema=DemoUser,
            system="System prompt",
            user="Generate Dave",
            max_retries=2,
        )
    assert "Failed to generate valid DemoUser after 3 attempts" in str(exc.value)
    assert len(fake.call_history) == 3

