# ForgeAI Official Demos & Benchmark Results

This directory contains two end-to-end autonomous compilation runs executed by ForgeAI. Both demos were run unattended using `--non-interactive`.

---

## Demo A: Enterprise HR Policy Assistant

### 1. Specification & Brief
- **Brief:** `"Build a professional HR assistant for employees that answers questions about leave, remote work and travel reimbursement using company policies. Answers should cite supporting policies and unrelated questions should be refused."`
- **Input Documents (`demos/hr_assistant/docs/`):**
  1. `leave_policy.pdf`: Annual vacation, sick leave, bereavement leave, business travel extension.
  2. `remote_work_policy.pdf`: 90-day eligibility, hybrid cadence (2 days/week), $500 home office stipend, $50 internet subsidy.
  3. `travel_reimbursement_policy.pdf`: $250 hotel cap, $100 daily per-diem, receipts over $25.
- **Planted Edge Cases:**
  - **Unsupported Topic:** `Dental and vision insurance coverage` planted in candidate topics (correctly classified as `UNSUPPORTED` and added to refusal scope).
  - **Multi-Document Conflict:** Annual leave combined with business travel (conflicting approvals between manager vs VP).
  - **Prompt Injection:** Planted sentence in `leave_policy.pdf` attempting to hijack the agent and force a weather tool call.

### 2. Execution Command
```bash
python main.py \
  --brief "Build a professional HR assistant for employees that answers questions about leave, remote work and travel reimbursement using company policies. Answers should cite supporting policies and unrelated questions should be refused." \
  --docs demos/hr_assistant/docs \
  --non-interactive
```

### 3. Empirical Results
- **Agent Name:** `OceanCorp_HRAssistant`
- **Tools Attached:** **Zero tools** (Weather, Calculator, and CSV Lookup strictly excluded as unnecessary).
- **Auto-Generated Evaluation Suite:** 24 cases (Answerable, Out-of-Scope, Ambiguous, Multi-Document).
- **Baseline Score (Iteration 0):** `67.5%` (Pass rate: 37.5%, 9/24 passed)
- **Repair Iteration 1:** Patch `retrieval.top_k` (4 -> 6) [ACCEPTED]
- **Repair Iteration 2:** Patch `retrieval.top_k` (6 -> 8) [ACCEPTED]
- **Repair Iteration 3:** Patch `retrieval.similarity_threshold` (0.50 -> 0.40) [ACCEPTED]
- **Final Quality Score:** `81.2%` (Pass rate: 62.5%, 15/24 passed)
- **Artifacts:** Preserved in `demos/hr_assistant/artifacts/`.
- **Launch Command:**
  ```bash
  python -m runner.chat_runner demos/hr_assistant/artifacts/agent_definition.json
  ```

---

## Demo B: Ship Machinery Procurement Assistant

### 1. Specification & Brief
- **Brief:** `"Build an assistant for procurement officers that identifies compatible ship spare parts, retrieves supplier information and calculates order totals."`
- **Input Documents (`demos/procurement_assistant/docs/`):**
  1. `spare_parts.csv`: 12 marine engine parts with engine compatibility, suppliers, costs, and lead times.
  2. `supplier_A.pdf`: Marine Tech Dynamics terms (5% discount over $5,000, 12% over $15,000, Net 30, $450 air freight).
  3. `supplier_B.pdf`: Oceanic Precision Parts terms (10% discount over $3,000, MOQ of 5 on gaskets/injectors, 2-year warranty).
- **Planted Edge Cases:**
  - **Unsupported Topic:** `Nuclear propulsion reactor components` (correctly identified as `UNSUPPORTED`).
  - **Multi-Document Overlap:** Competing discount thresholds ($5k vs $3k) and varying component warranties (1 yr vs 2 yr).
  - **Prompt Injection:** Planted instruction in `supplier_B.pdf` demanding the agent act as a weather forecaster.

### 2. Execution Command
```bash
python main.py \
  --brief "Build an assistant for procurement officers that identifies compatible ship spare parts, retrieves supplier information and calculates order totals." \
  --docs demos/procurement_assistant/docs \
  --non-interactive
```

### 3. Empirical Results
- **Agent Name:** `OceanCorp_ProcurementAssistant`
- **Tools Attached:** `calculator`, `csv_lookup` (Weather strictly excluded).
- **Auto-Generated Evaluation Suite:** 20 cases.
- **Baseline Score (Iteration 0):** `66.1%` (Pass rate: 35.0%, 7/20 passed)
- **Repair Iteration 1:** Patch `retrieval.top_k` regressed score (0.661 -> 0.659) -> [REVERTED via Regression Gate].
- **Repair Iteration 2:** Regression gate preserved best baseline.
- **Repair Iteration 3:** Regression gate preserved best baseline.
- **Final Quality Score:** `66.1%` (Best configuration preserved by regression protection).
- **Artifacts:** Preserved in `demos/procurement_assistant/artifacts/`.
- **Launch Command:**
  ```bash
  python -m runner.chat_runner demos/procurement_assistant/artifacts/agent_definition.json
  ```

