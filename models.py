from pydantic import BaseModel
from typing import Optional

class ChatMessage(BaseModel):
    text: str

class ChatResponse(BaseModel):
    response: str
    sources_count: int

class KnowledgeItem(BaseModel):
    id: Optional[str] = None
    content: str
    category: str = "general"

class UploadResponse(BaseModel):
    success: bool
    message: str
    items_added: int