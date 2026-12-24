"""API data contracts.

These models define the boundary between client and server. They are
deliberately independent of how prediction is implemented: the same contract
holds whether a dummy or a fine-tuned transformer sits behind it.
"""

from pydantic import BaseModel, Field, field_validator

from sdp.taxonomy import DefectClass

MAX_CODE_LENGTH = 50_000


class PredictionRequest(BaseModel):
    """A request to classify a source code snippet."""

    code: str = Field(
        ...,
        min_length=1,
        max_length=MAX_CODE_LENGTH,
        description="Source code to analyse (C++).",
    )

    @field_validator("code")
    @classmethod
    def reject_blank(cls, value: str) -> str:
        """Whitespace-only input has nothing to classify."""
        if not value.strip():
            raise ValueError("code must not be blank")
        return value

    model_config = {
        "json_schema_extra": {
            "examples": [{"code": "int main() {\n    int x = 1\n    return 0;\n}"}]
        }
    }


class ClassProbability(BaseModel):
    """Model score for one defect class.

    The field is named `probability` for API stability, but the value is an
    uncalibrated model score: the evaluation (M8) found the model overconfident.
    """

    label: DefectClass
    probability: float = Field(..., ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    """The classification result for one snippet."""

    predicted_class: DefectClass = Field(..., description="Highest-scoring class.")
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Model score of the winner (not a calibrated probability)."
    )
    probabilities: list[ClassProbability] = Field(
        ..., description="Model scores for all classes, in class-ID order; they sum to 1."
    )
    model_name: str = Field(..., description="Identifier of the predictor used.")
    is_placeholder: bool = Field(
        ..., description="True when output is random and carries no meaning."
    )
    truncated: bool = Field(
        False,
        description="True when the input exceeded the 512-token window and its end was not read.",
    )
    tokens_total: int | None = Field(
        None, ge=0, description="Token count of the full input, special tokens included."
    )
    tokens_read: int | None = Field(
        None, ge=0, description="Tokens the model actually read (at most 512)."
    )
    device: str | None = Field(None, description="Device the prediction ran on, e.g. 'cuda'.")


class HealthResponse(BaseModel):
    """Service liveness and loaded-model information."""

    status: str
    model_name: str
    num_classes: int
    is_placeholder: bool = Field(
        ..., description="True when the loaded predictor returns random output."
    )
    device: str | None = Field(None, description="Device the model runs on, e.g. 'cuda'.")
    precision: str | None = Field(None, description="'bf16' or 'fp32'.")
    checkpoint_sha256: str | None = Field(
        None, description="SHA-256 of the verified model checkpoint."
    )
