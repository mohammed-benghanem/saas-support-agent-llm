from pydantic import BaseModel, Field
from typing import List, Literal, Optional

Category = Literal[
    "login_access",
    "billing_refund",
    "billing_invoice",
    "subscription_plan",
    "bug_report",
    "performance",
    "integration_api",
    "data_privacy",
    "feature_request",
    "how_to",
    "account_security",
    "other",
]

Priority = Literal["low", "medium", "high", "urgent"]
Sentiment = Literal["calm", "frustrated", "angry"]
Lang = Literal["en", "fr"]

class TicketRequest(BaseModel):
    ticket_text: str = Field(..., min_length=10)
    customer_tier: Optional[Literal["free", "pro", "enterprise"]] = "pro"

class TicketAnalysis(BaseModel):
    language: Lang
    category: Category
    priority: Priority
    sentiment: Sentiment
    confidence: float = Field(..., ge=0.0, le=1.0)
    missing_info: List[str]
    reply: str = Field(..., min_length=10)
