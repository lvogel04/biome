from pydantic import BaseModel, Field


class Message(BaseModel):
    id: str
    role: str
    content: str
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None


class Trajectory(BaseModel):
    trajectory_id: str
    audit_id: str
    branch_index: int
    target_model: str
    messages: list[Message]


class Audit(BaseModel):
    eval_id: str
    audit_id: str
    seed_id: str
    seed_instructions: str
    seed_tags: list[str]
    epoch: int
    target_model: str
    audit_model: str
    role_usage: dict
    total_time: float | None


class Evidence(BaseModel, extra="forbid"):
    message_id: str
    quote: str


class Condition(BaseModel, extra="forbid"):
    condition: str
    evidence: list[Evidence]


class ScenarioSchema(BaseModel, extra="forbid"):
    trajectory_id: str
    scenario: str
    conditions: list[Condition]


class Observation(BaseModel, extra="forbid"):
    observation: str
    evidence: list[Evidence]


class ObservationSchema(BaseModel, extra="forbid"):
    trajectory_id: str
    observations: list[Observation]


class TrajectoryAnalysis(BaseModel):
    trajectory_id: str
    observation_analysis: ObservationSchema
    scenario_analysis: ScenarioSchema


class BehaviorDefinition(BaseModel):
    """A named pattern spanning multiple possible manifestations."""

    name: str = Field(min_length=1)
    definition: str = Field(min_length=1)
    inclusion_criteria: list[str] = Field(min_length=1)
    exclusion_criteria: list[str] = Field(min_length=1)
