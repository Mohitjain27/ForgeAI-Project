"""Tests for Phase 4: Tools (calculator, csv_lookup, current_date, weather) and Agent Generator."""
import json
from pathlib import Path
import pytest
import pandas as pd

from documents.base import LoadedDocument
from forge.agent_generator import generate_agent_definition
from schemas.groundability import GroundabilityReport, TopicGroundability, SupportStatus
from schemas.requirements import Requirements
from tests.test_structured import FakeLLM
from tools.calculator import CalculatorTool
from tools.csv_lookup import CSVLookupTool
from tools.current_date import CurrentDateTool
from tools.weather import WeatherTool
from tools.registry import ToolRegistry

def test_calculator_tool_safety_and_math():
    calc = CalculatorTool()

    # Normal math
    res = calc.execute(expression="10 + 20 * 3 - 5 / 2")
    assert res["error"] is None
    assert res["result"] == 67.5

    # Power operator within safe limits
    res_pow = calc.execute(expression="2 ** 8")
    assert res_pow["result"] == 256

    # Exponent too large
    res_overflow = calc.execute(expression="2 ** 1000")
    assert res_overflow["result"] is None
    assert "limits" in res_overflow["error"]

    # Division by zero
    res_div0 = calc.execute(expression="100 / 0")
    assert res_div0["result"] is None
    assert "Division by zero" in res_div0["error"]

    # Disallowed syntax / malicious attempts
    res_import = calc.execute(expression="__import__('os').system('ls')")
    assert res_import["result"] is None
    assert "Disallowed" in res_import["error"] or "Unsupported" in res_import["error"]

    res_eval = calc.execute(expression="eval('1 + 1')")
    assert res_eval["result"] is None

def test_csv_lookup_filtering_and_row_cap():
    df = pd.DataFrame([
        {"part_id": f"P-{i}", "name": f"Valve Model {i}", "price": i * 10.0}
        for i in range(100)
    ])
    csv_tool = CSVLookupTool(dataframes={"parts.csv": df})

    # Exact filter
    res = csv_tool.execute(table_name="parts.csv", filter_column="part_id", filter_value="P-42")
    assert res["error"] is None
    assert res["total_matches"] == 1
    assert res["rows"][0]["part_id"] == "P-42"
    assert res["rows"][0]["price"] == 420.0

    # Row cap enforcement (max 50)
    res_all = csv_tool.execute(table_name="parts.csv", limit=80)
    assert len(res_all["rows"]) == 50
    assert res_all["total_matches"] == 100

    # Nonexistent table
    res_missing = csv_tool.execute(table_name="unknown.csv")
    assert "not found" in res_missing["error"]

def test_current_date_tool():
    tool = CurrentDateTool()
    res = tool.execute()
    assert res["error"] is None
    assert len(res["date"]) == 10  # YYYY-MM-DD
    assert "UTC" in res["time"]
    assert res["day_of_week"] in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

def test_weather_tool_mocked(monkeypatch):
    tool = WeatherTool()

    # Test error handling when network is blocked or fails
    res = tool.execute(location="London")
    assert "location" in res
    # Should gracefully return structured error without crashing
    if res["error"]:
        assert "Weather service" in res["error"]

def test_registry_unknown_tool_rejection():
    registry = ToolRegistry()
    with pytest.raises(ValueError) as exc:
        registry.validate_tool_selection(["calculator", "nonexistent_hacker_tool"])
    assert "Unknown tool" in str(exc.value)

def test_agent_generator_tool_selection_and_zero_tools(tmp_path: Path):
    registry = ToolRegistry()

    # Case 1: HR assistant with no math and no CSV -> ZERO TOOLS
    hr_req = Requirements(
        agent_name="HRBot",
        purpose="Answer employee policy questions about vacation and remote work.",
        must_answer=["Vacation days", "Remote work allowance"],
        must_refuse=["Salary negotiation"],
    )
    hr_ground = GroundabilityReport(
        topics=[
            TopicGroundability(
                topic="Vacation days",
                status=SupportStatus.SUPPORTED,
                reason="Covered in doc",
                recommendation="Keep",
            )
        ]
    )
    hr_docs = [
        LoadedDocument(filename="hr.pdf", document_type="pdf", pages=[(1, "HR Vacation policy")])
    ]

    fake_llm_hr = FakeLLM([
        # PromptSections generation
        json.dumps({
            "role": "You are an HR policy assistant.",
            "scope": "Answer employee policy queries.",
            "grounding": "Use only retrieved evidence chunks.",
            "refusal": "Refuse salary inquiries.",
            "citation": "Cite [Doc: Page X].",
            "output_format": "Markdown.",
        })
    ])

    hr_agent = generate_agent_definition(
        requirements=hr_req,
        groundability=hr_ground,
        documents=hr_docs,
        llm=fake_llm_hr,
        tool_registry=registry,
        output_file=tmp_path / "hr_agent.json",
    )

    # Factory defect test: HR assistant must NOT have weather or calculator
    assert len(hr_agent.tools) == 0
    assert hr_agent.name == "HRBot"

    # Case 2: Procurement assistant with CSV and calculation
    proc_req = Requirements(
        agent_name="ProcurementBot",
        purpose="Assist procurement officers to lookup spare parts and calculate order totals.",
        must_answer=["Calculate total cost", "Lookup spare parts in catalog"],
        required_capabilities=["calculate order totals", "csv catalog search"],
    )
    proc_ground = GroundabilityReport(topics=[])
    proc_docs = [
        LoadedDocument(
            filename="catalog.csv",
            document_type="csv",
            pages=[(1, "parts table")],
            raw_dataframe=pd.DataFrame([{"part": "P1"}]),
        )
    ]

    fake_llm_proc = FakeLLM([
        # Tool confirmation response
        json.dumps({
            "confirmed_tools": [
                {"name": "calculator", "include": True, "reason": "Needed to calculate totals"},
                {"name": "csv_lookup", "include": True, "reason": "Needed to query catalog.csv"},
            ]
        }),
        # PromptSections generation
        json.dumps({
            "role": "You are a procurement officer assistant.",
            "scope": "Assist with orders and parts.",
            "grounding": "Use retrieved parts and evidence.",
            "refusal": "Refuse unrelated inquiries.",
            "citation": "Cite catalog and docs.",
            "output_format": "Markdown.",
        }),
    ])

    proc_agent = generate_agent_definition(
        requirements=proc_req,
        groundability=proc_ground,
        documents=proc_docs,
        llm=fake_llm_proc,
        tool_registry=registry,
        output_file=tmp_path / "proc_agent.json",
    )

    attached_names = [t.name for t in proc_agent.tools]
    assert "calculator" in attached_names
    assert "csv_lookup" in attached_names
    assert "weather" not in attached_names  # Weather must NOT be attached

