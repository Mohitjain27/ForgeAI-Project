"""Safe AST calculator tool: evaluates arithmetic expressions without eval."""
import ast
import operator
from typing import Any, Dict

from tools.base import BaseTool

SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

class SafeASTEvaluator(ast.NodeVisitor):
    def visit_Expression(self, node: ast.Expression) -> Any:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> Any:
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value)}")

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)

        # Protect against gigantic power computations (e.g. 9**999999)
        if op_type == ast.Pow:
            if right > 100 or left > 100000:
                raise ValueError("Exponent or base exceeds safe evaluation limits.")

        return SAFE_OPERATORS[op_type](left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        op_type = type(node.op)
        if op_type not in SAFE_OPERATORS:
            raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
        operand = self.visit(node.operand)
        return SAFE_OPERATORS[op_type](operand)

    def generic_visit(self, node: ast.AST) -> Any:
        raise ValueError(f"Disallowed AST expression node: {type(node).__name__}")

class CalculatorTool(BaseTool):
    name = "calculator"
    description = "Safely evaluates mathematical and arithmetic expressions. Never use eval()."
    input_schema = {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "Mathematical expression, e.g. '120 * 4.5 + 50'"}
        },
        "required": ["expression"],
    }
    output_schema = {
        "type": "object",
        "properties": {
            "result": {"type": ["number", "null"]},
            "error": {"type": ["string", "null"]}
        }
    }
    use_when = "Perform arithmetic calculations, calculate totals, sums, discounts, or unit conversions."
    keywords = ["calculate", "math", "total", "sum", "multiply", "divide", "arithmetic", "cost", "price calculation"]

    def execute(self, expression: str = "", **kwargs: Any) -> Dict[str, Any]:
        expr = expression.strip()
        if not expr:
            return {"result": None, "error": "Empty expression"}

        try:
            tree = ast.parse(expr, mode="eval")
            evaluator = SafeASTEvaluator()
            val = evaluator.visit(tree)
            return {"result": val, "error": None}
        except ZeroDivisionError:
            return {"result": None, "error": "Division by zero"}
        except Exception as e:
            return {"result": None, "error": f"Evaluation error: {str(e)}"}

