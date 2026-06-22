from pydantic import BaseModel
from typing import Optional, List


class RegisterRequest(BaseModel):
    username: str
    password: str
    role: Optional[str] = "user"
    admin_code: Optional[str] = None


class LoginRequest(BaseModel):
    username: str
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class CurrentUserResponse(BaseModel):
    username: str
    role: str


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default_session"


class RetrievedChunk(BaseModel):
    filename: str
    page_number: Optional[str | int] = None
    text: Optional[str] = None
    score: Optional[float] = None
    rrf_rank: Optional[int] = None
    rerank_score: Optional[float] = None


class RagTrace(BaseModel):
    tool_used: bool
    tool_name: str
    query: Optional[str] = None
    expanded_query: Optional[str] = None
    step_back_question: Optional[str] = None
    step_back_answer: Optional[str] = None
    expansion_type: Optional[str] = None
    hypothetical_doc: Optional[str] = None
    retrieval_stage: Optional[str] = None
    grade_score: Optional[str] = None
    grade_route: Optional[str] = None
    rewrite_needed: Optional[bool] = None
    rewrite_strategy: Optional[str] = None
    rewrite_query: Optional[str] = None
    rerank_enabled: Optional[bool] = None
    rerank_applied: Optional[bool] = None
    rerank_model: Optional[str] = None
    rerank_endpoint: Optional[str] = None
    rerank_error: Optional[str] = None
    retrieval_mode: Optional[str] = None
    candidate_k: Optional[int] = None
    leaf_retrieve_level: Optional[int] = None
    auto_merge_enabled: Optional[bool] = None
    auto_merge_applied: Optional[bool] = None
    auto_merge_threshold: Optional[int] = None
    auto_merge_replaced_chunks: Optional[int] = None
    auto_merge_steps: Optional[int] = None
    retrieved_chunks: Optional[List[RetrievedChunk]] = None
    initial_retrieved_chunks: Optional[List[RetrievedChunk]] = None
    expanded_retrieved_chunks: Optional[List[RetrievedChunk]] = None


class ChatResponse(BaseModel):
    response: str
    rag_trace: Optional[RagTrace] = None


class MessageInfo(BaseModel):
    type: str
    content: str
    timestamp: str
    rag_trace: Optional[RagTrace] = None


class SessionMessagesResponse(BaseModel):
    messages: List[MessageInfo]


class SessionInfo(BaseModel):
    session_id: str
    updated_at: str
    message_count: int


class SessionListResponse(BaseModel):
    sessions: List[SessionInfo]


class SessionDeleteResponse(BaseModel):
    session_id: str
    message: str


class DocumentInfo(BaseModel):
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]


class DocumentUploadResponse(BaseModel):
    filename: str
    chunks_processed: int
    message: str


class DocumentUploadStartResponse(BaseModel):
    job_id: str
    filename: str
    message: str


class UploadStepInfo(BaseModel):
    key: str
    label: str
    percent: int
    status: str
    message: str = ""


class DocumentUploadJobResponse(BaseModel):
    job_id: str
    filename: str
    status: str
    current_step: str
    message: str
    total_chunks: int = 0
    processed_chunks: int = 0
    error: Optional[str] = None
    created_at: str
    updated_at: str
    steps: List[UploadStepInfo]


class DocumentDeleteStartResponse(BaseModel):
    job_id: str
    filename: str
    message: str


class DocumentDeleteJobResponse(DocumentUploadJobResponse):
    pass


class DocumentDeleteResponse(BaseModel):
    filename: str
    chunks_deleted: int
    message: str


# ============================================================
# 多 Agent 协作 & 状态持久化相关 Schema
# ============================================================

class HybridChatRequest(BaseModel):
    """混合架构统一对话请求"""
    message: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None


class HybridChatResponse(BaseModel):
    """混合架构对话响应"""
    success: bool
    response: str
    agent_used: Optional[str] = None
    task_type: Optional[str] = None
    complexity: Optional[str] = None
    session_id: Optional[str] = None
    fallback_used: Optional[bool] = None
    fallback_reason: Optional[str] = None
    metadata: Optional[dict] = None


class TaskStateResponse(BaseModel):
    """任务状态查询响应"""
    task_id: str
    status: str
    progress: int
    current_step: Optional[int] = None
    total_steps: Optional[int] = None
    goal: Optional[str] = None
    updated_at: Optional[str] = None
    last_checkpoint: Optional[str] = None
    duration: Optional[float] = None
    total_tokens: Optional[int] = None
    agent_name: Optional[str] = None
    agent_used: Optional[str] = None
    final_response: Optional[str] = None
    state_data: Optional[dict] = None
    history: Optional[list] = None


class TaskListItem(BaseModel):
    """任务列表中的单个任务"""
    task_id: str
    goal: Optional[str] = None
    status: str = "unknown"
    user_id: Optional[str] = None
    current_step: int = 0
    total_steps: int = 0
    updated_at: Optional[str] = None


class TaskListResponse(BaseModel):
    """任务列表响应"""
    tasks: List[TaskListItem] = []
    total: int = 0


class UserMemoryResponse(BaseModel):
    """用户记忆查询响应"""
    user_id: str
    total_memories: int
    semantic_memories: list = []
    episodic_memories: list = []
    procedural_memories: list = []
    has_vector_memory: bool = True


class AgentInfo(BaseModel):
    """单个 Agent 信息"""
    name: str
    description: Optional[str] = None
    capabilities: list = []
    status: str = "idle"
    execution_count: int = 0
    success_rate: float = 1.0
    avg_duration: float = 0.0


class AgentListResponse(BaseModel):
    """Agent 列表响应"""
    agents: List[AgentInfo]
    total: int
