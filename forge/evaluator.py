"""Evaluator: executes the full evaluation suite against the generic AgentRuntime."""
import time
from typing import List
from pydantic import BaseModel

from runner.chat_runner import AgentRuntime, AgentResponse
from schemas.evaluation import EvalCase, EvalSet
from utils.logging_setup import logger

class EvaluationTrace(BaseModel):
    case: EvalCase
    response: AgentResponse
    latency_ms: float

def run_evaluation_suite(
    runtime: AgentRuntime,
    eval_set: EvalSet,
) -> List[EvaluationTrace]:
    """Execute every test case in the eval set through AgentRuntime, capturing outputs and latencies."""
    logger.info(f"[INFO] Executing evaluation suite ({len(eval_set.cases)} cases)...")
    traces: List[EvaluationTrace] = []

    for idx, case in enumerate(eval_set.cases, start=1):
        start_time = time.time()
        try:
            response = runtime.run(case.question)
        except Exception as e:
            logger.error(f"[ERROR] Evaluation execution failed for case '{case.id}': {e}")
            response = AgentResponse(
                answer=f"Execution error: {str(e)}",
                sources=[],
                confidence=0.0,
                retrieved_chunk_ids=[],
                tool_calls=[],
            )
        elapsed_ms = (time.time() - start_time) * 1000.0

        traces.append(
            EvaluationTrace(
                case=case,
                response=response,
                latency_ms=round(elapsed_ms, 2),
            )
        )

    logger.info(f"[INFO] Completed execution of {len(traces)} eval traces.")
    return traces

