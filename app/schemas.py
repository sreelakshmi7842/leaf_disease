from pydantic import BaseModel, Field
from typing import Dict

class HealthResponse(BaseModel):
    status: str = Field(
        ..., 
        description="The general status of the service API. Should be 'ok'.", 
        examples=["ok"]
    )
    model_loaded: bool = Field(
        ..., 
        description="Boolean indicating whether the PyTorch model checkpoint was successfully loaded into memory at startup.", 
        examples=[True]
    )

class PredictionResponse(BaseModel):
    predicted_class: str = Field(
        ..., 
        description="The predicted class name of the leaf sample disease or healthy state.", 
        examples=["tomato___early_blight"]
    )
    confidence: float = Field(
        ..., 
        description="Softmax probability confidence score (boundary range between 0.0 and 1.0).", 
        examples=[0.948]
    )
    is_diseased: bool = Field(
        ..., 
        description="Derived classification flag based on whether the total healthy probability is below (1.0 - DISEASE_THRESHOLD).", 
        examples=[True]
    )
    probabilities: Dict[str, float] = Field(
        ..., 
        description="The full probability mapping dictionary matching every classified class to its softmax score value.", 
        examples=[{"tomato___early_blight": 0.948, "tomato___healthy": 0.012, "apple___healthy": 0.04}]
    )

class ErrorResponse(BaseModel):
    detail: str = Field(
        ..., 
        description="Human-readable detail/cause of the encountered API exception.", 
        examples=["Payload Too Large: image exceeds the maximum 5MB limit."]
    )
    error_code: str = Field(
        ..., 
        description="Unique string matching predefined internal system error tags.", 
        examples=["PAYLOAD_TOO_LARGE"]
    )

