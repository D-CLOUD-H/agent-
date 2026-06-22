import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from react_agent import storage
from auth import authenticate_user, create_access_token, get_current_user, get_db, get_password_hash, require_admin, resolve_role
from backend.agent.adapters import KnowledgeReActAgent, PlanExecuteAdapter
from backend.agent.memory_bridge import MemoryBridge
from backend.multi_agent.router_agent_v2 import SmartRouterAgent
from guardrails import GuardrailAction, get_guardrail
from document_loader import DocumentLoader
from embedding import embedding_service
from milvus_client import MilvusManager
from milvus_writer import MilvusWriter
from models import User
from parent_chunk_store import ParentChunkStore
from schemas import (
    AgentInfo,
    AgentListResponse,
    AuthResponse,
    CurrentUserResponse,
    DocumentDeleteJobResponse,
    DocumentDeleteResponse,
    DocumentDeleteStartResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadJobResponse,
    DocumentUploadResponse,
    DocumentUploadStartResponse,
    HybridChatRequest,
    HybridChatResponse,
    LoginRequest,
    MessageInfo,
    RegisterRequest,
    SessionDeleteResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
    TaskListItem,
    TaskListResponse,
    TaskStateResponse,
    UserMemoryResponse,
)
from upload_jobs import DELETE_STEPS, delete_job_manager, upload_job_manager

#resolve解析为绝对路径
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
UPLOAD_DIR = DATA_DIR / "documents"

loader = DocumentLoader()
parent_chunk_store = ParentChunkStore()
milvus_manager = MilvusManager()
milvus_writer = MilvusWriter(embedding_service=embedding_service, milvus_manager=milvus_manager)

router = APIRouter()


def _remove_bm25_stats_for_filename(filename: str) -> None:
    """删除 Milvus 中该文件对应 chunk 前，先从持久化 BM25 统计中扣减。"""
    rows = milvus_manager.query_all(
        filter_expr=f'filename == "{filename}"',
        output_fields=["text"],
    )
    texts = [r.get("text") or "" for r in rows]
    embedding_service.increment_remove_documents(texts)


@router.post("/auth/register", response_model=AuthResponse)
async def register(request: RegisterRequest, db: Session = Depends(get_db)):
    username = (request.username or "").strip()
    password = (request.password or "").strip()
    if not username or not password:
        raise HTTPException(status_code=400, detail="用户名和密码不能为空")

    exists = db.query(User).filter(User.username == username).first()
    if exists:
        raise HTTPException(status_code=409, detail="用户名已存在")

    role = resolve_role(request.role, request.admin_code)
    user = User(username=username, password_hash=get_password_hash(password), role=role)
    db.add(user)
    db.commit()

    token = create_access_token(username=username, role=role)
    return AuthResponse(access_token=token, username=username, role=role)


@router.post("/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = authenticate_user(db, request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token = create_access_token(username=user.username, role=user.role)
    return AuthResponse(access_token=token, username=user.username, role=user.role)


@router.get("/auth/me", response_model=CurrentUserResponse)
async def me(current_user: User = Depends(get_current_user)):
    return CurrentUserResponse(username=current_user.username, role=current_user.role)


@router.get("/sessions/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(session_id: str, current_user: User = Depends(get_current_user)):
    """获取指定会话的所有消息"""
    try:
        messages = [
            MessageInfo(
                type=msg["type"],
                content=msg["content"],
                timestamp=msg["timestamp"],
                rag_trace=msg.get("rag_trace"),
            )
            for msg in storage.get_session_messages(current_user.username, session_id)
        ]
        return SessionMessagesResponse(messages=messages)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(current_user: User = Depends(get_current_user)):
    """获取当前用户的所有会话列表"""
    try:
        sessions = [SessionInfo(**item) for item in storage.list_session_infos(current_user.username)]
        sessions.sort(key=lambda x: x.updated_at, reverse=True)
        return SessionListResponse(sessions=sessions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str, current_user: User = Depends(get_current_user)):
    """删除当前用户的指定会话"""
    try:
        deleted = storage.delete_session(current_user.username, session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="会话不存在")
        return SessionDeleteResponse(session_id=session_id, message="成功删除会话")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def _is_supported_document(filename: str) -> bool:
    file_lower = filename.lower()
    return (
        file_lower.endswith(".pdf")#返回一个bool值
        or file_lower.endswith((".docx", ".doc"))
        or file_lower.endswith((".xlsx", ".xls"))
    )


async def _save_upload_file(file: UploadFile, file_path: Path) -> None:
    """按块写入上传文件，避免大文件一次性读入内存。"""
    with open(file_path, "wb") as f:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


def _process_upload_job(job_id: str, file_path: str, filename: str) -> None:
    """后台执行耗时的解析、分块、向量化入库，并持续更新任务进度。"""
    failed_step = "cleanup"
    try:
        upload_job_manager.complete_step(job_id, "upload", "文件已保存到服务器")

        failed_step = "cleanup"
        upload_job_manager.update_step(job_id, "cleanup", 10, "running", "正在清理同名旧文档")
        milvus_manager.init_collection()
        delete_expr = f'filename == "{filename}"'
        try:
            _remove_bm25_stats_for_filename(filename)
        except Exception:
            pass
        try:
            milvus_manager.delete(delete_expr)
        except Exception:
            pass
        try:
            parent_chunk_store.delete_by_filename(filename)
        except Exception:
            pass
        upload_job_manager.complete_step(job_id, "cleanup", "旧版本清理完成")

        failed_step = "parse"
        upload_job_manager.update_step(job_id, "parse", 5, "running", "正在解析文档并执行三级分块")
        new_docs = loader.load_document(file_path, filename)
        if not new_docs:
            raise ValueError("文档处理失败，未能提取内容")

        parent_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
        leaf_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3]
        if not leaf_docs:
            raise ValueError("文档处理失败，未生成可检索叶子分块")
        upload_job_manager.complete_step(
            job_id,
            "parse",
            f"解析完成：父级分块 {len(parent_docs)} 个，叶子分块 {len(leaf_docs)} 个",
        )

        failed_step = "parent_store"
        upload_job_manager.update_step(job_id, "parent_store", 20, "running", "正在写入父级分块")
        parent_chunk_store.upsert_documents(parent_docs)
        upload_job_manager.complete_step(job_id, "parent_store", f"父级分块已入库：{len(parent_docs)} 个")

        failed_step = "vector_store"
        total_leaf = len(leaf_docs)
        upload_job_manager.update_step(
            job_id,
            "vector_store",
            0,
            "running",
            f"正在向量化入库：0 / {total_leaf}",
            total_chunks=total_leaf,
            processed_chunks=0,
        )

        def _on_vector_progress(processed: int, total: int) -> None:
            percent = round(processed * 100 / total) if total else 100
            upload_job_manager.update_step(
                job_id,
                "vector_store",
                percent,
                "running",
                f"正在向量化入库：{processed} / {total}",
                total_chunks=total,
                processed_chunks=processed,
            )

        milvus_writer.write_documents(leaf_docs, progress_callback=_on_vector_progress)
        upload_job_manager.complete_step(job_id, "vector_store", f"向量化入库完成：{total_leaf} 个叶子分块")
        upload_job_manager.complete_job(job_id, f"成功上传并处理 {filename}")
    except Exception as e:
        upload_job_manager.fail_job(job_id, failed_step, str(e))


def _process_delete_job(job_id: str, filename: str) -> None:
    """后台执行文档删除，并把每个删除阶段同步给前端行内进度卡片。"""
    failed_step = "prepare"
    try:
        failed_step = "prepare"
        delete_job_manager.update_step(job_id, "prepare", 20, "running", "正在初始化 Milvus 集合")
        milvus_manager.init_collection()
        delete_expr = f'filename == "{filename}"'
        delete_job_manager.complete_step(job_id, "prepare", "删除任务已创建")

        failed_step = "bm25"
        delete_job_manager.update_step(job_id, "bm25", 20, "running", "正在同步 BM25 统计")
        _remove_bm25_stats_for_filename(filename)
        delete_job_manager.complete_step(job_id, "bm25", "BM25 统计已同步")

        failed_step = "milvus"
        delete_job_manager.update_step(job_id, "milvus", 30, "running", "正在删除 Milvus 向量数据")
        result = milvus_manager.delete(delete_expr)
        deleted_count = result.get("delete_count", 0) if isinstance(result, dict) else 0
        delete_job_manager.complete_step(job_id, "milvus", f"向量数据已删除：{deleted_count} 条")

        failed_step = "parent_store"
        delete_job_manager.update_step(job_id, "parent_store", 30, "running", "正在删除 PostgreSQL 父级分块")
        parent_chunk_store.delete_by_filename(filename)
        delete_job_manager.complete_step(job_id, "parent_store", "父级分块已删除")

        # 完成摘要会由前端保留 3 秒，再自动从文档列表移除。
        delete_job_manager.complete_job(job_id, f"已删除 {filename}，向量数据 {deleted_count} 条")
    except Exception as e:
        delete_job_manager.fail_job(job_id, failed_step, str(e))


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(_: User = Depends(require_admin)):
    """获取已上传的文档列表（管理员）"""
    try:
        milvus_manager.init_collection()

        results = milvus_manager.query(
            output_fields=["filename", "file_type"],
            limit=10000,
        )

        file_stats = {}
        for item in results:
            filename = item.get("filename", "")
            file_type = item.get("file_type", "")
            if filename not in file_stats:
                file_stats[filename] = {
                    "filename": filename,
                    "file_type": file_type,
                    "chunk_count": 0,
                }
            file_stats[filename]["chunk_count"] += 1

        documents = [DocumentInfo(**stats) for stats in file_stats.values()]
        return DocumentListResponse(documents=documents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取文档列表失败: {str(e)}")

@router.post("/documents/upload/async", response_model=DocumentUploadStartResponse)
async def upload_document_async(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    _: User = Depends(require_admin),
):
    """轻量版异步上传：文件落盘后立即返回 job_id，后台继续解析和向量化。"""
    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    if not _is_supported_document(filename):
        raise HTTPException(status_code=400, detail="仅支持 PDF、Word 和 Excel 文档")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    job = upload_job_manager.create_job(filename)
    file_path = UPLOAD_DIR / filename

    try:
        upload_job_manager.update_step(job["job_id"], "upload", 1, "running", "正在保存文件到服务器")
        await _save_upload_file(file, file_path)
        upload_job_manager.complete_step(job["job_id"], "upload", "文件已上传，等待后台处理")
    except Exception as e:
        upload_job_manager.fail_job(job["job_id"], "upload", f"文件保存失败: {e}")
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")

    background_tasks.add_task(_process_upload_job, job["job_id"], str(file_path), filename)
    return DocumentUploadStartResponse(
        job_id=job["job_id"],
        filename=filename,
        message="文件已上传，正在后台解析和向量化入库",
    )


@router.get("/documents/upload/jobs/{job_id}", response_model=DocumentUploadJobResponse)
async def get_upload_job(job_id: str, _: User = Depends(require_admin)):
    job = upload_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="上传任务不存在或已过期")
    return DocumentUploadJobResponse(**job)


@router.get("/documents/upload/jobs", response_model=list[DocumentUploadJobResponse])
async def list_upload_jobs(_: User = Depends(require_admin)):
    jobs = upload_job_manager.list_jobs()
    jobs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return [DocumentUploadJobResponse(**job) for job in jobs]


@router.delete("/documents/delete/async/{filename}", response_model=DocumentDeleteStartResponse)
async def delete_document_async(
    filename: str,
    background_tasks: BackgroundTasks,
    _: User = Depends(require_admin),
):
    """轻量版异步删除：立即返回 job_id，实际删除在后台执行。"""
    job = delete_job_manager.create_job(
        filename,
        steps=DELETE_STEPS,
        current_step="prepare",
        message="等待删除",
        completion_step="parent_store",
    )
    delete_job_manager.update_step(job["job_id"], "prepare", 1, "running", "删除任务已提交")
    background_tasks.add_task(_process_delete_job, job["job_id"], filename)
    return DocumentDeleteStartResponse(
        job_id=job["job_id"],
        filename=filename,
        message=f"正在删除 {filename}",
    )


@router.get("/documents/delete/jobs/{job_id}", response_model=DocumentDeleteJobResponse)
async def get_delete_job(job_id: str, _: User = Depends(require_admin)):
    job = delete_job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="删除任务不存在或已过期")
    return DocumentDeleteJobResponse(**job)


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...), _: User = Depends(require_admin)):
    """上传文档并进行 embedding（管理员）"""
    try:
        filename = file.filename or ""
        file_lower = filename.lower()
        if not filename:
            raise HTTPException(status_code=400, detail="文件名不能为空")
        if not (
            file_lower.endswith(".pdf")
            or file_lower.endswith((".docx", ".doc"))
            or file_lower.endswith((".xlsx", ".xls"))
        ):
            raise HTTPException(status_code=400, detail="仅支持 PDF、Word 和 Excel 文档")

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        milvus_manager.init_collection()

        delete_expr = f'filename == "{filename}"'
        try:
            _remove_bm25_stats_for_filename(filename)
        except Exception:
            pass
        try:
            milvus_manager.delete(delete_expr)
        except Exception:
            pass
        try:
            parent_chunk_store.delete_by_filename(filename)
        except Exception:
            pass

        file_path = UPLOAD_DIR / filename
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        try:
            new_docs = loader.load_document(str(file_path), filename)
        except Exception as doc_err:
            raise HTTPException(status_code=500, detail=f"文档处理失败: {doc_err}")

        if not new_docs:
            raise HTTPException(status_code=500, detail="文档处理失败，未能提取内容")

        parent_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) in (1, 2)]
        leaf_docs = [doc for doc in new_docs if int(doc.get("chunk_level", 0) or 0) == 3]
        if not leaf_docs:
            raise HTTPException(status_code=500, detail="文档处理失败，未生成可检索叶子分块")

        parent_chunk_store.upsert_documents(parent_docs)
        milvus_writer.write_documents(leaf_docs)

        return DocumentUploadResponse(
            filename=filename,
            chunks_processed=len(leaf_docs),
            message=(
                f"成功上传并处理 {filename}，叶子分块 {len(leaf_docs)} 个，"
                f"父级分块 {len(parent_docs)} 个（存入 PostgreSQL）"
            ),
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档上传失败: {str(e)}")


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(filename: str, _: User = Depends(require_admin)):
    """删除文档在 Milvus 中的向量（保留本地文件，管理员）"""
    try:
        milvus_manager.init_collection()

        delete_expr = f'filename == "{filename}"'
        _remove_bm25_stats_for_filename(filename)
        result = milvus_manager.delete(delete_expr)
        parent_chunk_store.delete_by_filename(filename)

        return DocumentDeleteResponse(
            filename=filename,
            chunks_deleted=result.get("delete_count", 0) if isinstance(result, dict) else 0,
            message=f"成功删除文档 {filename} 的向量数据（本地文件已保留）",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除文档失败: {str(e)}")


# ============================================================
# 多 Agent 协作 & 状态持久化 API（阶段5：扩展API层）
# ============================================================

# --- 初始化智能路由器和记忆桥接层 ---
_hybrid_router = APIRouter(prefix="/api", tags=["多Agent协作", "状态持久化"])


def _init_hybrid_agent():
    """初始化混合架构 Agent（延迟加载）"""
    knowledge_agent = KnowledgeReActAgent()
    plan_execute_agent = PlanExecuteAdapter()
    router_agent = SmartRouterAgent(fallback_agent=knowledge_agent)

    # 注册各 Agent
    router_agent.register_agent("knowledge_react_agent", knowledge_agent)
    router_agent.register_agent("plan_execute_agent", plan_execute_agent)

    return router_agent


_router_agent: SmartRouterAgent | None = None
_memory_bridge: MemoryBridge | None = None


def _get_router_agent() -> SmartRouterAgent:
    """获取智能路由器实例（延迟初始化）"""
    global _router_agent
    if _router_agent is None:
        _router_agent = _init_hybrid_agent()
    return _router_agent


def _get_memory_bridge() -> MemoryBridge:
    """获取记忆桥接层实例（延迟初始化）"""
    global _memory_bridge
    if _memory_bridge is None:
        _memory_bridge = MemoryBridge()
    return _memory_bridge


# ============================================================
# 1. /api/chat：统一对话入口（Router调度Agent）
# ============================================================

@_hybrid_router.post("/chat", response_model=HybridChatResponse)
async def hybrid_chat_endpoint(
    request: HybridChatRequest,
    current_user: User = Depends(get_current_user),
):
    """
    混合架构统一对话入口

    通过智能路由器自动调度合适的 Agent 处理请求：
    - knowledge_react_agent：知识库问答（ReAct模式）
    - analysis_plan_agent：数据分析（Plan-Execute模式）
    - document_plan_agent：文档处理（Plan-Execute模式）

    安全护栏（Guardrails）：
    - 输入过滤：检查 Prompt 注入、恶意指令、敏感词
    - Token 预算：控制单次请求和用户的每日用量
    - 输出过滤：检查系统指令泄露、敏感信息泄露
    """
    try:
        # 确定用户和会话
        user_id = request.user_id or current_user.username
        session_id = request.session_id or f"session_{user_id}"

        # ============================================================
        # 护栏检查（输入 + Token 预算）
        # ============================================================
        guardrail = get_guardrail()
        guardrail_result = await guardrail.check_request(
            text=request.message,
            user_id=user_id,
            session_id=session_id,
        )

        if not guardrail_result.passed:
            # 阻止请求
            raise HTTPException(
                status_code=400,
                detail=guardrail_result.error_message,
            )

        # 调用智能路由器
        result = await _get_router_agent().route_and_execute(
            query=request.message,
            user_id=user_id,
            session_id=session_id,
        )

        # 汇总结果文本（用于输出检查）
        response_text = result.get("result", "")

        # ============================================================
        # 护栏检查（输出过滤）
        # ============================================================
        if response_text:
            output_result = await guardrail.check_output(response_text)
            if not output_result.passed:
                if output_result.action == GuardrailAction.REDACT:
                    # 替换敏感内容
                    response_text = guardrail.redact_output(response_text)

        # 记录 Token 消耗（输出 Token 按响应的 1/3 近似估算）
        estimated_input = guardrail.token_budget.estimate_tokens(request.message)
        estimated_output = guardrail.token_budget.estimate_tokens(response_text)
        guardrail.token_budget.record_usage(user_id, estimated_input + estimated_output)

        return HybridChatResponse(
            success=result.get("success", False),
            response=response_text,
            agent_used=result.get("agent_used"),
            task_type=result.get("task_type"),
            complexity=result.get("complexity"),
            session_id=result.get("session_id"),
            fallback_used=result.get("fallback_used", False),
            fallback_reason=result.get("fallback_reason"),
            metadata={
                **(result.get("metadata") or {}),
                "guardrail": {
                    "estimated_input_tokens": estimated_input,
                    "estimated_output_tokens": estimated_output,
                },
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        message = str(e)
        match = re.search(r"Error code:\s*(\d{3})", message)
        if match:
            code = int(match.group(1))
            if code == 429:
                raise HTTPException(
                    status_code=429,
                    detail=(
                        "上游模型服务触发限流/额度限制（429）。"
                        f"原始错误：{message}"
                    ),
                )
            if code in (401, 403):
                raise HTTPException(status_code=code, detail=message)
            raise HTTPException(status_code=code, detail=message)
        raise HTTPException(status_code=500, detail=message)


@_hybrid_router.post("/chat/stream")
async def hybrid_chat_stream_endpoint(
    request: Request,
    current_user: User = Depends(get_current_user),
):
    """
    统一对话入口（流式版本）

    只支持 JSON 格式。
    """
    return await _handle_stream_json(request, current_user)


async def _handle_stream_json(request: Request, current_user: User):
    """处理 JSON 格式的流式请求"""
    try:
        body = await request.json()
        message = body.get("message", "")
        session_id = body.get("session_id", f"session_{current_user.username}")
        user_id = body.get("user_id", current_user.username)
    except Exception:
        raise HTTPException(status_code=400, detail="请求体必须是有效的 JSON 格式")

    return await _stream_response(message, user_id, session_id, current_user)


async def _stream_response(
    message: str,
    user_id: str,
    session_id: str,
    current_user: User,
):
    """统一构建流式响应"""
    guardrail = get_guardrail()
    guardrail_result = await guardrail.check_request(
        text=message,
        user_id=user_id,
        session_id=session_id,
    )

    if not guardrail_result.passed:
        async def error_generator():
            error_data = {"type": "error", "content": guardrail_result.error_message}
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"
        return StreamingResponse(
            error_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def event_generator():
        collected_output = ""
        try:
            async for event in _get_router_agent().route_and_execute_stream(
                query=message,
                user_id=user_id,
                session_id=session_id,
                context=None,
            ):
                # 收集输出文本（用于输出检查和 Token 统计）
                if isinstance(event, dict) and event.get("type") == "content":
                    collected_output += event.get("content", "")

                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

            # 流式结束后：输出检查和 Token 记录
            if collected_output:
                output_result = await guardrail.check_output(collected_output)
                if not output_result.passed:
                    if output_result.action == GuardrailAction.REDACT:
                        collected_output = guardrail.redact_output(collected_output)

            # 记录 Token 消耗
            estimated_input = guardrail.token_budget.estimate_tokens(message)
            estimated_output = guardrail.token_budget.estimate_tokens(collected_output)
            guardrail.token_budget.record_usage(user_id, estimated_input + estimated_output)

        except Exception as e:
            error_data = {"type": "error", "content": str(e)}
            yield f"data: {json.dumps(error_data)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ============================================================
# 2. /api/tasks：任务列表
# ============================================================

@_hybrid_router.get("/tasks", response_model=TaskListResponse)
async def list_tasks(
    limit: int = 10,
    status_filter: Optional[str] = None,
    current_user: User = Depends(get_current_user),
):
    """
    获取最近的任务列表

    对接 TaskStateManager，按更新时间倒序返回。
    """
    try:
        bridge = _get_memory_bridge()

        tasks = bridge.list_tasks(
            limit=limit,
            status_filter=status_filter,
            user_id=current_user.username,
        )

        task_items = [
            TaskListItem(
                task_id=t["task_id"],
                goal=t.get("goal"),
                status=t.get("status", "unknown"),
                user_id=t.get("user_id"),
                current_step=t.get("current_step", 0),
                total_steps=t.get("total_steps", 0),
                updated_at=datetime.fromtimestamp(t["updated_at"]).strftime("%Y-%m-%d %H:%M:%S") if t.get("updated_at") else None,
            )
            for t in tasks
        ]

        return TaskListResponse(tasks=task_items, total=len(task_items))

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取任务列表失败: {str(e)}")


# ============================================================
# 3. /api/tasks/{task_id}：查询任务状态（对接TaskStateManager）
# ============================================================

@_hybrid_router.get("/tasks/{task_id}", response_model=TaskStateResponse)
async def get_task_state(
    task_id: str,
    include_history: bool = False,
    current_user: User = Depends(get_current_user),
):
    """
    查询任务执行状态

    对接 TaskStateManager，支持：
    - 查询当前任务进度
    - 获取任务历史版本（用于断点恢复）
    """
    try:
        bridge = _get_memory_bridge()

        # 加载任务状态
        state = bridge.load_task_state(task_id=task_id)

        if not state:
            raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在")

        # 计算进度
        current_step = state.get("current_step", 0)
        total_steps = state.get("total_steps", 0)
        if total_steps and total_steps > 0:
            progress = int((current_step / total_steps) * 100)
        else:
            progress = 100 if state.get("status") == "completed" else 0

        # 转换时间戳为字符串
        updated_at = state.get("updated_at")
        if isinstance(updated_at, (int, float)):
            from datetime import datetime
            updated_at = datetime.fromtimestamp(updated_at).isoformat()
        
        last_checkpoint = state.get("last_checkpoint")
        if isinstance(last_checkpoint, (int, float)):
            from datetime import datetime
            last_checkpoint = datetime.fromtimestamp(last_checkpoint).isoformat()

        # 构建响应
        response_data = {
            "task_id": task_id,
            "status": state.get("status", "unknown"),
            "progress": progress,
            "current_step": current_step,
            "total_steps": total_steps,
            "goal": state.get("goal"),
            "updated_at": updated_at,
            "last_checkpoint": last_checkpoint,
            "duration": state.get("duration", 0.0),
            "total_tokens": state.get("total_tokens", 0),
            "agent_name": state.get("agent_name") or state.get("agent_used"),
            "agent_used": state.get("agent_used") or state.get("agent_name"),
            "final_response": state.get("final_response"),
            "state_data": state,
        }

        # 可选：获取历史版本
        if include_history:
            try:
                history = bridge.get_task_history(task_id=task_id)
                response_data["history"] = history
            except Exception:
                response_data["history"] = []

        return TaskStateResponse(**response_data)

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"查询任务状态失败: {str(e)}")


@_hybrid_router.post("/tasks/{task_id}/resume", response_model=TaskStateResponse)
async def resume_task_state(
    task_id: str,
    current_user: User = Depends(get_current_user),
):
    """
    从断点恢复任务状态

    加载最近一次保存的任务状态，用于断点续传。
    """
    try:
        bridge = _get_memory_bridge()

        state = bridge.load_task_state(task_id=task_id)

        if not state:
            raise HTTPException(status_code=404, detail=f"任务 {task_id} 不存在，无法恢复")

        # 记录追踪
        bridge.log_trace(
            "task_resumed",
            level="info",
            data={
                "task_id": task_id,
                "user_id": current_user.username,
                "last_checkpoint": state.get("last_checkpoint"),
            },
        )

        # 计算进度
        current_step = state.get("current_step", 0)
        total_steps = state.get("total_steps", 0)
        if total_steps and total_steps > 0:
            progress = int((current_step / total_steps) * 100)
        else:
            progress = 100 if state.get("status") == "completed" else 0

        # 转换时间戳
        updated_at = state.get("updated_at")
        if isinstance(updated_at, (int, float)):
            from datetime import datetime
            updated_at = datetime.fromtimestamp(updated_at).isoformat()
        
        last_checkpoint = state.get("last_checkpoint")
        if isinstance(last_checkpoint, (int, float)):
            from datetime import datetime
            last_checkpoint = datetime.fromtimestamp(last_checkpoint).isoformat()

        return TaskStateResponse(
            task_id=task_id,
            status=state.get("status", "resumed"),
            progress=progress,
            current_step=current_step,
            total_steps=total_steps,
            goal=state.get("goal"),
            updated_at=updated_at,
            last_checkpoint=last_checkpoint,
            duration=state.get("duration", 0.0),
            total_tokens=state.get("total_tokens", 0),
            agent_name=state.get("agent_name") or state.get("agent_used"),
            agent_used=state.get("agent_used") or state.get("agent_name"),
            final_response=state.get("final_response"),
            state_data=state,
        )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"恢复任务失败: {str(e)}")


# ============================================================
# 3. /api/memory/{user_id}：查询用户记忆（对接LongTermMemory）
# ============================================================

@_hybrid_router.get("/memory/{user_id}", response_model=UserMemoryResponse)
async def get_user_memory(
    user_id: str,
    memory_type: str = "all",
    current_user: User = Depends(get_current_user),
):
    """
    查询用户的长期记忆

    对接 VectorLongTermMemory，支持：
    - 查询语义记忆（事实、概念、偏好）
    - 查询情景记忆（成功/失败经验）
    - 查询程序记忆（技能、操作流程）
    """
    try:
        bridge = _get_memory_bridge()

        # 获取用户画像
        profile = bridge.get_user_profile(user_id=user_id)

        response_data = {
            "user_id": user_id,
            "total_memories": profile.get("total_memories", 0),
            "semantic_memories": profile.get("semantic_memories", []),
            "episodic_memories": profile.get("episodic_memories", []),
            "procedural_memories": [],
            "has_vector_memory": profile.get("has_vector_memory", True),
        }

        # 按记忆类型过滤（可选）
        if memory_type == "semantic":
            response_data["episodic_memories"] = []
            response_data["procedural_memories"] = []
        elif memory_type == "episodic":
            response_data["semantic_memories"] = []
            response_data["procedural_memories"] = []

        return UserMemoryResponse(**response_data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询用户记忆失败: {str(e)}")


@_hybrid_router.delete("/memory/{user_id}")
async def clear_user_memory(
    user_id: str,
    current_user: User = Depends(require_admin),
):
    """
    清除指定用户的所有记忆（管理员）
    """
    try:
        bridge = _get_memory_bridge()
        bridge.clear_all(user_id=user_id)

        return {
            "success": True,
            "user_id": user_id,
            "message": f"已清除用户 {user_id} 的所有记忆",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"清除用户记忆失败: {str(e)}")


# ============================================================
# 4. /api/agents：获取所有Agent的能力列表
# ============================================================

@_hybrid_router.get("/agents", response_model=AgentListResponse)
async def list_agents(
    current_user: User = Depends(get_current_user),
):
    """
    获取当前所有注册的 Agent 能力列表

    返回各 Agent 的名称、描述、能力列表等信息，
    供前端展示和智能调度参考。
    """
    try:
        router_agent = _get_router_agent()
        agents_info = router_agent.get_registered_agents()

        agent_list = []
        for name, info in agents_info.items():
            agent_list.append(AgentInfo(
                name=name,
                description=info.get("description", ""),
                capabilities=info.get("capabilities", []),
                status=info.get("status", "idle"),
                execution_count=info.get("execution_count", 0),
                success_rate=info.get("success_rate", 1.0),
                avg_duration=info.get("avg_duration", 0.0),
            ))

        return AgentListResponse(
            agents=agent_list,
            total=len(agent_list),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取Agent列表失败: {str(e)}")


@_hybrid_router.get("/agents/{agent_name}", response_model=AgentInfo)
async def get_agent_info(
    agent_name: str,
    current_user: User = Depends(get_current_user),
):
    """获取单个 Agent 的详细信息"""
    try:
        router_agent = _get_router_agent()
        agents_info = router_agent.get_registered_agents()

        if agent_name not in agents_info:
            raise HTTPException(status_code=404, detail=f"Agent {agent_name} 不存在")

        info = agents_info[agent_name]
        return AgentInfo(
            name=agent_name,
            description=info.get("description", ""),
            capabilities=info.get("capabilities", []),
            status=info.get("status", "idle"),
            execution_count=info.get("execution_count", 0),
            success_rate=info.get("success_rate", 1.0),
            avg_duration=info.get("avg_duration", 0.0),
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取Agent信息失败: {str(e)}")
