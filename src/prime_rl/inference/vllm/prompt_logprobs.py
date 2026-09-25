from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class PromptLogprobRequest(BaseModel):
    token_ids: list[int] = Field(min_length=1)
    target_start: int = Field(ge=0)
    target_end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_target_span(self):
        if self.target_start >= self.target_end:
            raise ValueError("target_start must be less than target_end")
        if self.target_end > len(self.token_ids):
            raise ValueError("target_end must not exceed token_ids length")
        return self


class PromptLogprobBatchRequest(BaseModel):
    model: str
    requests: list[PromptLogprobRequest] = Field(min_length=1)
    max_concurrency: int = Field(128, ge=1)


class PromptLogprobResult(BaseModel):
    logprob: float
    num_cached_tokens: int | None = None


class PromptLogprobBatchResponse(BaseModel):
    results: list[PromptLogprobResult]
