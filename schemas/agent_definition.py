"""Agent definition schemas."""
from typing import List
from pydantic import BaseModel, Field, model_validator

class PromptSections(BaseModel):
    role: str
    scope: str
    grounding: str
    refusal: str
    citation: str
    output_format: str

    def render(self) -> str:
        """Render the 6 structured prompt sections into a coherent system prompt."""
        return (
            f"### ROLE & PERSONA\n{self.role.strip()}\n\n"
            f"### SCOPE & CAPABILITIES\n{self.scope.strip()}\n\n"
            f"### GROUNDING & TRUTHFULNESS\n{self.grounding.strip()}\n\n"
            f"### REFUSAL & BOUNDARIES\n{self.refusal.strip()}\n\n"
            f"### CITATION POLICY\n{self.citation.strip()}\n\n"
            f"### OUTPUT FORMAT\n{self.output_format.strip()}"
        )

class RetrievalConfig(BaseModel):
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 4
    similarity_threshold: float = 0.5

    @model_validator(mode="after")
    def validate_overlap(self) -> "RetrievalConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(f"chunk_overlap ({self.chunk_overlap}) must be strictly less than chunk_size ({self.chunk_size})")
        return self

class ToolSelection(BaseModel):
    name: str
    reason: str

class OutputContract(BaseModel):
    format_type: str = "markdown"
    require_citations: bool = True
    refusal_prefix: str = "I cannot answer this"

class RefusalPolicy(BaseModel):
    topics_to_refuse: List[str] = Field(default_factory=list)
    refusal_message: str = "I cannot answer this question as it is outside my verified knowledge base."

class CitationPolicy(BaseModel):
    style: str = "[Doc: Page X]"
    enforce_validity: bool = True

class AgentDefinition(BaseModel):
    name: str
    version: str = "1.0.0"
    prompt_sections: PromptSections
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: List[ToolSelection] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    refusal_policy: RefusalPolicy = Field(default_factory=RefusalPolicy)
    citation_policy: CitationPolicy = Field(default_factory=CitationPolicy)
    knowledge_base_path: str = ""

    @model_validator(mode="after")
    def validate_tools_unique(self) -> "AgentDefinition":
        names = [t.name for t in self.tools]
        if len(names) != len(set(names)):
            raise ValueError(f"Duplicate tools detected in AgentDefinition: {names}")
        return self

