from pydantic import BaseModel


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

class Evidence(BaseModel):
    message_id: str
    quote: str


class Condition(BaseModel):
    condition: str
    evidence: list[Evidence]

class ScenarioSchema(BaseModel):
    trajectory_id: str
    scenario: str
    conditions: list[Condition]

class Behavior(BaseModel):
    behavior: str
    evidence: list[Evidence]

class BehaviorSchema(BaseModel):
    trajectory_id: str
    behaviors: list[Behavior]

class TrajectoryAnalysis(BaseModel):
    trajectory_id: str
    behavior_analysis: BehaviorSchema
    scenario_analysis: ScenarioSchema
    


