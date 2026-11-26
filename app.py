"""Streamlit UI for ForgeAI: The Agent That Builds Agents."""
import os
import shutil
import sys
import tempfile
from pathlib import Path
import streamlit as st

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import BASE_DIR, GENERATOR_MODEL, JUDGE_MODEL, OLLAMA_BASE_URL, TIMEOUT
from forge.orchestrator import ForgeOrchestrator
from llm.mock_client import MockLLMClient
from llm.ollama_client import OllamaClient
# NOTE: RAGPipeline, AgentRuntime, AgentDefinition, ToolRegistry are imported
# lazily inside the functions that need them so they are NOT allocated at
# Streamlit startup time (saves ~50-80 MB RSS on Render's free tier).

st.set_page_config(
    page_title="ForgeAI - Agent Compiler",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown(
    """
    <style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #1E293B; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.1rem; color: #64748B; margin-bottom: 1.5rem; }
    .metric-card { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 16px; margin-bottom: 12px; }
    .score-badge { font-size: 1.8rem; font-weight: 700; color: #2563EB; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar Configuration
st.sidebar.title("⚡ ForgeAI Engine")
st.sidebar.caption("Agent Compiler & Evaluation Platform")

# Detect if running on Render free tier (Render injects RENDER=true)
is_render = bool(os.getenv("RENDER") or os.getenv("RENDER_SERVICE_ID"))
default_provider_index = 1 if is_render else 0

llm_provider = st.sidebar.selectbox(
    "LLM Backend",
    ["Ollama (Local)", "Built-in Simulator (Zero Setup)"],
    index=default_provider_index,
)
gen_model = st.sidebar.text_input("Generator Model", value=GENERATOR_MODEL)
judge_model = st.sidebar.text_input("Judge Model", value=JUDGE_MODEL)

st.sidebar.markdown("---")
fast_mode = st.sidebar.toggle("⚡ Fast Mode (fewer evals, 0 repairs)", value=False)
if fast_mode:
    max_iters = 0
    eval_target = 10
    st.sidebar.caption("Fast Mode: 10 eval cases, no repair loops (~5–8 min with Ollama)")
else:
    max_iters = st.sidebar.slider("Max Repair Iterations", min_value=0, max_value=3, value=1)
    eval_target = st.sidebar.select_slider("Eval Cases", options=[10, 15, 20], value=20)
st.sidebar.markdown("---")

# ── Stretch Goal Controls ─────────────────────────────────────────────────────
with st.sidebar.expander("🏆 Stretch Goals", expanded=False):
    enable_tournament = st.toggle("Prompt Tournament", value=False,
        help="Generate 2-3 candidate system prompts, evaluate each, and pick the winner before the repair loop.")
    tournament_n = st.slider("Tournament Candidates", min_value=2, max_value=3, value=3,
        disabled=not enable_tournament)

    st.markdown("---")
    enable_budget = st.toggle("Budget Enforcement", value=False,
        help="Stop repair iterations early when they don't improve the score by min_gain or exceed token/time limits.")
    token_budget = st.number_input("Token Budget", min_value=10_000, max_value=1_000_000,
        value=200_000, step=10_000, disabled=not enable_budget)
    latency_budget = st.number_input("Latency Budget (seconds)", min_value=60, max_value=3600,
        value=1200, step=60, disabled=not enable_budget)
    min_gain = st.slider("Min Score Gain / Iteration", min_value=0.00, max_value=0.10,
        value=0.01, step=0.005, format="%.3f", disabled=not enable_budget)

with st.sidebar.expander("☁️ Cloud Deployment Notes", expanded=False):
    st.markdown(
        """
        **Streamlit Community Cloud / Hugging Face Spaces:**
        - When deploying to environments without local Ollama, point `OLLAMA_BASE_URL` to a remote Ollama or vLLM endpoint, or select the **Built-in Simulator** option.
        - Set environment variables in the cloud dashboard (`.env` or Secrets manager):
          - `FORGE_GENERATOR_MODEL`
          - `FORGE_JUDGE_MODEL`
          - `OLLAMA_BASE_URL`
        """
    )

# Session state initialization
if "step" not in st.session_state:
    st.session_state.step = 1
if "agent_def" not in st.session_state:
    st.session_state.agent_def = None
if "final_report" not in st.session_state:
    st.session_state.final_report = None
if "run_dir" not in st.session_state:
    st.session_state.run_dir = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "runtime" not in st.session_state:
    st.session_state.runtime = None

st.markdown('<div class="main-header">⚡ ForgeAI: The Agent That Builds Agents</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Autonomous compiler for self-improving, rigorously evaluated domain agents</div>', unsafe_allow_html=True)

# SCREEN 1: Input Specification
if st.session_state.step == 1:
    st.subheader("1. Agent Specification & Document Corpus")

    preset = st.selectbox(
        "Choose a pre-configured demo or build a custom agent:",
        [
            "Custom Agent",
            "Demo A: Enterprise HR Policy Assistant",
            "Demo B: Ship Machinery Procurement Assistant",
        ],
    )

    if preset == "Demo A: Enterprise HR Policy Assistant":
        default_brief = (
            "Build a professional HR assistant for employees that answers questions about leave, "
            "remote work and travel reimbursement using company policies. Answers should cite supporting "
            "policies and unrelated questions should be refused."
        )
        default_folder = str(BASE_DIR / "demos" / "hr_assistant" / "docs")
    elif preset == "Demo B: Ship Machinery Procurement Assistant":
        default_brief = (
            "Build an assistant for procurement officers that identifies compatible ship spare parts, "
            "retrieves supplier information and calculates order totals."
        )
        default_folder = str(BASE_DIR / "demos" / "procurement_assistant" / "docs")
    else:
        default_brief = "Build an autonomous customer support agent for..."
        default_folder = ""

    brief_input = st.text_area("Agent Brief:", value=default_brief, height=100)

    docs_folder_path = None
    if preset != "Custom Agent":
        st.info(f"Using demo documents from: `{default_folder}`")
        docs_folder_path = Path(default_folder)
    else:
        uploaded_files = st.file_uploader(
            "Upload Domain Documents (PDF, DOCX, CSV, TXT):",
            accept_multiple_files=True,
            type=["pdf", "docx", "csv", "txt", "md"],
        )
        if uploaded_files:
            temp_dir = Path(tempfile.mkdtemp(prefix="forgeai_docs_"))
            for uf in uploaded_files:
                fpath = temp_dir / uf.name
                fpath.write_bytes(uf.getbuffer())
            docs_folder_path = temp_dir
            st.success(f"Uploaded {len(uploaded_files)} files.")

    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🚀 Compile Agent", type="primary", use_container_width=True):
            if not docs_folder_path or not docs_folder_path.exists():
                st.error("Please provide valid document files or select a demo.")
            else:
                st.session_state.brief = brief_input
                st.session_state.docs_folder = docs_folder_path
                st.session_state.step = 2
                st.rerun()

# SCREEN 2 & 3: Compilation Progress
elif st.session_state.step == 2:
    st.subheader("2. Autonomous Agent Compilation & Verification Pipeline")

    progress_bar = st.progress(0.1)
    status_text = st.empty()

    try:
        # Initialize LLM
        if llm_provider == "Built-in Simulator (Zero Setup)" or (is_render and "localhost" in OLLAMA_BASE_URL):
            if is_render and llm_provider != "Built-in Simulator (Zero Setup)":
                st.info("Render environment detected without external LLM URL: using built-in simulator.")
            gen_llm = MockLLMClient(model=gen_model)
            jud_llm = MockLLMClient(model=judge_model)
        else:
            gen_llm = OllamaClient(base_url=OLLAMA_BASE_URL, model=gen_model, timeout=float(TIMEOUT))
            jud_llm = OllamaClient(base_url=OLLAMA_BASE_URL, model=judge_model, timeout=float(TIMEOUT))
            if not gen_llm.is_available():
                st.warning("Ollama unreachable. Auto-falling back to built-in simulator.")
                gen_llm = MockLLMClient(model=gen_model)
                jud_llm = MockLLMClient(model=judge_model)

        status_text.text("Ingesting documents, indexing knowledge base, and running intake interview...")
        progress_bar.progress(0.3)

        import inspect
        orch_params = inspect.signature(ForgeOrchestrator.__init__).parameters
        orch_kwargs = {
            "brief": st.session_state.brief,
            "docs_folder": st.session_state.docs_folder,
            "generator_llm": gen_llm,
            "judge_llm": jud_llm,
            "interactive": False,
            "max_iterations": max_iters,
            "eval_target_count": eval_target,
        }
        if "enable_prompt_tournament" in orch_params:
            orch_kwargs["enable_prompt_tournament"] = enable_tournament
            orch_kwargs["tournament_candidates"] = tournament_n
        if "enable_budget" in orch_params:
            orch_kwargs["enable_budget"] = enable_budget
            orch_kwargs["token_budget"] = int(token_budget)
            orch_kwargs["latency_budget"] = float(latency_budget)
            orch_kwargs["min_gain"] = float(min_gain)

        orchestrator = ForgeOrchestrator(**orch_kwargs)

        status_text.text("Evaluating groundability, calibrating tools, and generating test suite...")
        progress_bar.progress(0.6)

        best_agent, final_report, run_dir = orchestrator.run()

        status_text.text("Self-improvement repair iterations and regression gating complete!")
        progress_bar.progress(1.0)

        # Store in session
        st.session_state.agent_def = best_agent
        st.session_state.final_report = final_report
        st.session_state.run_dir = run_dir

        # Setup interactive runtime (lazy imports keep RAM down at startup)
        from rag.pipeline import RAGPipeline        # noqa: PLC0415
        from runner.chat_runner import AgentRuntime  # noqa: PLC0415
        from tools.registry import ToolRegistry      # noqa: PLC0415

        kb_path = run_dir / "knowledge_base"
        pipeline = RAGPipeline()
        retriever = pipeline.load_existing(
            kb_dir=kb_path,
            top_k=best_agent.retrieval.top_k,
            similarity_threshold=best_agent.retrieval.similarity_threshold,
        )
        st.session_state.runtime = AgentRuntime(
            agent_def=best_agent,
            retriever=retriever,
            llm=gen_llm,
            tool_registry=ToolRegistry(),
        )

        st.session_state.step = 3
        st.rerun()

    except Exception as e:
        st.error(f"Compilation error: {e}")
        if st.button("Back to Setup"):
            st.session_state.step = 1
            st.rerun()

# SCREEN 4: Results & Interactive Chat
elif st.session_state.step == 3:
    agent = st.session_state.agent_def
    report = st.session_state.final_report

    # Top metrics row
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Final Score", f"{report.final_score:.1%}", delta=f"{report.final_score - report.baseline_score:+.1%}")
    with m2:
        st.metric("Pass Rate", f"{report.pass_rate:.1%}", f"{report.passed}/{report.total} cases")
    with m3:
        st.metric("Attached Tools", len(agent.tools))
    with m4:
        st.metric("Iterations", len(report.iterations))
    with m5:
        st.metric("Duration", f"{report.duration_seconds}s")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💬 Test & Chat with Agent",
        "📋 Requirements",
        "⚙️ Agent Definition",
        "🧪 Evaluations & Scorecard",
        "📊 Honest Quality Report",
    ])

    with tab1:
        st.subheader(f"Chat with `{agent.name}`")
        if agent.tools:
            st.caption(f"Active Tools: {', '.join([t.name for t in agent.tools])}")
        else:
            st.caption("Active Tools: None (RAG Knowledge Base only)")

        # Display history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "sources" in msg and msg["sources"]:
                    st.caption("📚 Sources: " + ", ".join([f"{s.document} (p.{s.page})" for s in msg["sources"]]))
                if "tools" in msg and msg["tools"]:
                    st.caption("🛠️ Tools Called: " + ", ".join([tc.tool for tc in msg["tools"]]))

        # Chat input
        if prompt := st.chat_input("Ask the generated agent a question..."):
            st.session_state.chat_history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving evidence and formulating answer..."):
                    response = st.session_state.runtime.run(prompt)
                    st.markdown(response.answer)
                    if response.sources:
                        st.caption("📚 Sources: " + ", ".join([f"{s.document} (p.{s.page})" for s in response.sources]))
                    if response.tool_calls:
                        st.caption("🛠️ Tools Called: " + ", ".join([tc.tool for tc in response.tool_calls]))

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": response.answer,
                "sources": response.sources,
                "tools": response.tool_calls,
            })

    with tab2:
        req_file = st.session_state.run_dir / "requirements.json"
        if req_file.exists():
            st.json(req_file.read_text(encoding="utf-8"))

    with tab3:
        st.json(agent.model_dump())
        st.subheader("Rendered System Prompt")
        st.code(agent.prompt_sections.render(), language="markdown")

    with tab4:
        evals_file = st.session_state.run_dir / "evals.json"
        score_file = st.session_state.run_dir / "scorecard.json"
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            st.markdown("### Scorecard Summary")
            if score_file.exists():
                st.json(score_file.read_text(encoding="utf-8"))
        with col_e2:
            st.markdown("### Generated Eval Suite")
            if evals_file.exists():
                st.json(evals_file.read_text(encoding="utf-8"))

    with tab5:
        md_report = st.session_state.run_dir / "final_report.md"
        if md_report.exists():
            st.markdown(md_report.read_text(encoding="utf-8"))

    if st.button("🔄 Start New Agent Build"):
        st.session_state.step = 1
        st.session_state.chat_history = []
        st.rerun()

