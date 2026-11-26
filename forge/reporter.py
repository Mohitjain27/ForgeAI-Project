"""Reporter: renders comprehensive, honest final quality reports in JSON and Markdown."""
from pathlib import Path
from schemas.report import FinalReport

def generate_markdown_report(report: FinalReport) -> str:
    """Render a human-readable, honest Markdown final evaluation report."""
    md = []
    md.append(f"# ForgeAI Agent Compilation Report: `{report.agent_name}`\n")
    md.append(f"**Compilation Status:** {'READY' if report.final_score >= 0.85 else 'SUB-OPTIMAL'}\n")
    md.append(f"- **Final Quality Score:** `{report.final_score:.1%}` (Baseline: `{report.baseline_score:.1%}`)")
    md.append(f"- **Pass Rate:** `{report.pass_rate:.1%}` ({report.passed}/{report.total} cases passed)")
    md.append(f"- **Generator Model:** `{report.generator_model}` | **Judge Model:** `{report.judge_model}`")
    md.append(f"- **Pipeline Duration:** `{report.duration_seconds}s`\n")

    md.append("## Category Performance")
    md.append("| Evaluation Category | Accuracy / Score |")
    md.append("| :--- | :--- |")
    for cat, score in report.category_scores.items():
        md.append(f"| `{cat}` | {score:.1%} |")
    md.append("")

    md.append("## Self-Improvement & Critic Optimization Loop")
    md.append(f"Total Iterations: {len(report.iterations)} (Baseline + {len(report.iterations) - 1} repair attempts)\n")
    for iter_log in report.iterations:
        status_icon = "PASS" if iter_log.accepted else "REVERTED"
        md.append(f"### Iteration {iter_log.iteration} [{status_icon}]")
        md.append(f"- **Score:** `{iter_log.score:.1%}` (Before: `{iter_log.score_before:.1%}`)")
        md.append(f"- **Decision / Reason:** {iter_log.note}")
        if iter_log.changes:
            md.append("- **Applied Changes:**")
            for c in iter_log.changes:
                md.append(f"  - `{c.component}`: `{c.old}` -> `{c.new}` ({c.reason})")
        md.append("")

    if report.unsupported_requirements:
        md.append("## Unsupported Requirements (Groundability Flags)")
        md.append("The following topics were identified as unsupported by the provided documents and routed to refusal boundaries:")
        for unsup in report.unsupported_requirements:
            md.append(f"- {unsup}")
        md.append("")

    if report.remaining_failures:
        md.append("## Honest Failure Analysis (Remaining Deficiencies)")
        md.append("The factory does not claim 100% perfection. The following cases failed and explain real runtime edge cases:")
        for fail in report.remaining_failures:
            md.append(f"- **Case `{fail['eval_id']}`** (Score: {fail.get('score', 0.0):.2f}): {fail.get('reason', 'N/A')}")
        md.append("")

    if report.tournament_comparison:
        md.append("## 🏆 Prompt Tournament Results")
        md.append(f"**Winner:** `{report.tournament_winner}`\n")
        md.append("| Variant | Score | Passed | Total | Rationale |")
        md.append("| :--- | :--- | :--- | :--- | :--- |")
        for row in report.tournament_comparison:
            winner_mark = " 🏆" if row["label"] == report.tournament_winner else ""
            md.append(
                f"| `{row['label']}`{winner_mark} | {row['score']:.1%} | "
                f"{row['passed']} | {row['total']} | {row.get('rationale', '')} |"
            )
        md.append("")

    if report.budget_summary:
        bs = report.budget_summary
        status = "✅ Within budget" if bs.get("budget_ok") else f"⚠️ {bs.get('stop_reason', 'Budget exceeded')}"
        md.append("## 💰 Budget Enforcement Summary")
        md.append(f"- **Status:** {status}")
        md.append(f"- **Tokens used:** `{bs.get('tokens_used', 0):,}` / `{bs.get('token_budget', 0):,}`")
        md.append(f"- **Elapsed:** `{bs.get('elapsed_seconds', 0):.1f}s` / `{bs.get('latency_budget_seconds', 0):.0f}s`")
        md.append(f"- **Min gain threshold:** `{bs.get('min_gain_threshold', 0):.2%}`")
        md.append("")

    md.append("## System Limitations & Tradeoffs")
    for lim in report.limitations:
        md.append(f"- {lim}")
    md.append("")

    return "\n".join(md)

def save_final_reports(report: FinalReport, run_dir: Path) -> None:
    """Write final_report.json and final_report.md."""
    json_path = run_dir / "final_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(report.model_dump_json(indent=2))

    md_content = generate_markdown_report(report)
    md_path = run_dir / "final_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

