"""
schemas.py

Pydantic request and response models for the NT Intertextuality Detector API.

These models are used by FastAPI to validate incoming request bodies and
to serialize outgoing response data. They also power the auto-generated
OpenAPI documentation available at /docs when the server is running.
"""

from pydantic import BaseModel, Field
from typing import List


class SearchRequest(BaseModel):
    """
    Request body for the POST /search endpoint.

    Attributes:
        verse_ref (str): A Romans verse reference in the format "Romans {chapter}:{verse}".
                         Examples: "Romans 1:17", "Romans 3:10", "Romans 9:33".
        top_k (int): Number of OT allusion candidates to return. Must be between 1 and 50.
                     Defaults to 10.
    """

    verse_ref: str = Field(
        ...,
        description="Romans verse reference, e.g. 'Romans 3:10'",
        examples=["Romans 3:10", "Romans 1:17"],
    )
    top_k: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Number of OT results to return (1–50). Defaults to 10.",
    )


class AllusionResult(BaseModel):
    """
    A single intertextuality detection result representing one OT candidate.

    Attributes:
        ot_ref (str): The OT verse reference, e.g. "Psalm 14:1".
        ot_text (str): The full text of the OT verse.
        tier (str): Confidence tier — one of "quotation", "allusion", "echo", "none".
        semantic_score (float): Cosine similarity score from FAISS search. Range [0, 1].
        lexical_score (float): Jaccard content-word overlap score. Range [0, 1].
    """

    ot_ref: str
    ot_text: str
    tier: str
    semantic_score: float
    lexical_score: float


class SearchResponse(BaseModel):
    """
    Response body for the POST /search endpoint.

    Attributes:
        romans_ref (str): The Romans verse reference that was searched, echoed back.
        romans_text (str): The full text of the Romans verse, for display alongside results.
        results (list[AllusionResult]): Ranked list of OT allusion candidates,
                                        ordered by semantic_score descending.
        count (int): Number of results returned (may be less than top_k if the
                     corpus is small or many results were filtered).
    """

    romans_ref: str
    romans_text: str
    results: List[AllusionResult]
    count: int
