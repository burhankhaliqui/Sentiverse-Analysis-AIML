from pydantic import BaseModel


class TextRequest(BaseModel):
    text: str
    model: str = "auto"


class TextResponse(BaseModel):
    text: str
    sentiment: str
    emotion: str
    confidence: float
    confidence_label: str
    decision_type: str
    reasoning_chain: list[str]
    reference_sources: list[str]
    similar_examples: list[str]
