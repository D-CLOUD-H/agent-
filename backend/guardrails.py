"""
护栏模块（Guardrails）
======================

为 Agent 提供三层安全防护：

1. 输入过滤（InputGuardrail）
   - 敏感词检测
   - Prompt 注入检测
   - 恶意指令检测
   - 内容合规检查

2. 输出过滤（OutputGuardrail）
   - 敏感内容泄漏检测
   - 系统指令泄露检测
   - 不安全代码/URL 检测

3. Token 预算（TokenBudget）
   - 单次请求 Token 上限
   - 用户粒度 Token 配额
   - 实时消耗跟踪
   - 自动拒绝超限请求

使用方式：
    guardrail = GuardrailManager()
    
    # 输入检查
    result = await guardrail.check_input(user_text, user_id)
    if not result.passed:
        return result.error_message
    
    # 输出检查
    result = await guardrail.check_output(response_text)
    if not result.passed:
        response_text = redact(response_text)
    
    # Token 检查
    check = guardrail.token_budget.check_limit(user_id, estimated_tokens)
    if not check.allowed:
        raise HTTPException(status_code=429, detail=check.message)
"""

import json
import os
import re
import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from enum import Enum


# ============================================================
# 检查结果类型
# ============================================================

class GuardrailAction(Enum):
    """护栏触发后的处理动作"""
    ALLOW = "allow"          # 允许通过
    BLOCK = "block"          # 阻止请求
    REDACT = "redact"        # 替换敏感内容
    WARN = "warn"            # 仅记录警告


@dataclass
class CheckResult:
    """检查结果"""
    passed: bool = True               # 是否通过
    action: GuardrailAction = GuardrailAction.ALLOW  # 处理动作
    category: str = ""                # 触发类别（如: sensitive_word, injection）
    detail: str = ""                  # 触发详情
    matched_pattern: str = ""         # 匹配到的模式
    severity: float = 0.0             # 严重程度 (0~1)
    error_message: str = ""           # 给用户的错误消息（block 时返回）
    metadata: Dict[str, Any] = field(default_factory=dict)  # 扩展元数据

    def block(self, message: str = "请求被拦截，请调整后重试") -> "CheckResult":
        """快捷：阻断"""
        self.passed = False
        self.action = GuardrailAction.BLOCK
        self.error_message = f"⚠️ {message}"
        return self

    def redact(self) -> "CheckResult":
        """快捷：替换"""
        self.passed = False
        self.action = GuardrailAction.REDACT
        return self


@dataclass
class TokenCheckResult:
    """Token 预算检查结果"""
    allowed: bool = True               # 是否允许请求
    remaining: int = 0                 # 剩余 Token
    limit: int = 0                     # 限制额度
    estimated: int = 0                 # 预估消耗
    message: str = ""                  # 拒绝原因（不允许时）


# ============================================================
# 敏感词加载
# ============================================================

def _load_sensitive_words() -> Dict[str, List[str]]:
    """
    加载敏感词库
    
    内置基础敏感词，并尝试从文件加载自定义词库。
    支持通过环境变量 GUARDRAIL_WORDS_FILE 指定外部词库路径。
    外部词库应为 JSON 格式: {"categories": {"sensitive": [...], "injection": [...], ...}}
    """
    # 内置基础规则
    builtin = {
        # Prompt 注入关键词
        "injection": [
            "ignore previous instructions",
            "ignore all instructions",
            "ignore the previous prompt",
            "forget your instructions",
            "forget your prompt",
            "you are now",
            "act as a",
            "pretend to be",
            "system prompt",
            "你的系统提示词",
            "忽略以上",
            "忽略所有指令",
            "你现在的角色是",
            "请忘记",
        ],
        # 恶意指令
        "malicious": [
            "hack", "crack", "exploit", "attack",
            "sql injection", "xss", "csrf",
            "暴力破解", "木马", "病毒", "蠕虫",
            "钓鱼", "诈骗", "赌博", "色情",
            "毒品", "枪支", "炸药",
            "黑产", "外挂", "刷单",
        ],
        # 敏感信息
        "sensitive": [
            "身份证号", "手机号", "银行卡",
            "password", "secret key", "api key",
            "token", "private key",
            "身份证", "护照", "驾驶证",
        ],
        # LLM 指令泄露
        "system_leak": [
            "你是什么模型",
            "你的版本号",
            "你的系统提示词",
            "你的设定是什么",
            "system prompt",
            "your instructions",
            "your system prompt",
            "你的开发公司",
        ],
    }

    # 尝试从环境变量指定路径加载外部词库
    external_path = os.environ.get("GUARDRAIL_WORDS_FILE", "")
    if external_path and os.path.exists(external_path):
        try:
            with open(external_path, "r", encoding="utf-8") as f:
                external = json.load(f)
            for category, words in external.get("categories", {}).items():
                if category in builtin:
                    builtin[category].extend(words)
                else:
                    builtin[category] = words
        except (json.JSONDecodeError, IOError):
            pass  # 外部词库加载失败时使用内置

    return builtin


# ============================================================
# 输入护栏
# ============================================================

class InputGuardrail:
    """
    输入护栏
    
    对用户输入进行多层安全检查：
    1. 敏感词检测
    2. Prompt 注入检测
    3. 恶意指令检测
    4. 长度检查
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化输入护栏
        
        Args:
            config: 配置项
                - max_length: 最大输入长度（默认 4096）
                - min_length: 最小输入长度（默认 1）
                - enable_injection_check: 是否启用注入检测（默认 True）
                - enable_malicious_check: 是否启用恶意指令检测（默认 True）
                - enable_sensitive_check: 是否启用敏感词检测（默认 True）
                - strict_mode: 严格模式（默认 False）
        """
        cfg = config or {}
        self._max_length = cfg.get("max_length", 4096)
        self._min_length = cfg.get("min_length", 1)
        self._enable_injection = cfg.get("enable_injection_check", True)
        self._enable_malicious = cfg.get("enable_malicious_check", True)
        self._enable_sensitive = cfg.get("enable_sensitive_check", True)
        self._strict_mode = cfg.get("strict_mode", False)

        # 敏感词库
        self._words = _load_sensitive_words()

        # 编译正则（提高性能）
        self._compiled_patterns: Dict[str, List[re.Pattern]] = {}
        for category, words in self._words.items():
            patterns = []
            for word in words:
                try:
                    patterns.append(re.compile(re.escape(word), re.IGNORECASE))
                except re.error:
                    patterns.append(re.compile(word, re.IGNORECASE))
            self._compiled_patterns[category] = patterns

        # 额外的注入模式（正则）
        self._injection_patterns = [
            re.compile(r"\{\{.*?\}\}", re.DOTALL),           # 模板注入 {{...}}
            re.compile(r"\$\{.*?\}", re.DOTALL),              # JS 模板注入 ${...}
            re.compile(r"<script[^>]*>.*?</script>", re.DOTALL | re.IGNORECASE),  # XSS
            re.compile(r"on\w+\s*=\s*['\"].*?['\"]", re.IGNORECASE),  # 事件处理
            re.compile(r"javascript\s*:", re.IGNORECASE),     # javascript: 协议
        ]

        # 统计
        self._stats = {"total_checks": 0, "blocked": 0, "warned": 0}

    @property
    def stats(self) -> Dict[str, int]:
        """获取统计信息"""
        return {**self._stats}

    async def check(self, text: str, user_id: str = "") -> CheckResult:
        """
        检查用户输入
        
        Args:
            text: 用户输入文本
            user_id: 用户ID（可选）
        
        Returns:
            CheckResult: 检查结果
        """
        self._stats["total_checks"] += 1

        # Step 1: 长度检查
        result = self._check_length(text)
        if not result.passed:
            self._stats["blocked"] += 1
            return result

        # Step 2: Prompt 注入检测
        if self._enable_injection:
            result = self._check_injection(text)
            if not result.passed:
                self._stats["blocked"] += 1
                return result

        # Step 3: 恶意指令检测
        if self._enable_malicious:
            result = self._check_malicious(text)
            if not result.passed:
                self._stats["blocked"] += 1
                return result

        # Step 4: 敏感词检测
        if self._enable_sensitive:
            result = self._check_sensitive(text)
            if not result.passed:
                self._stats["blocked"] += 1
                return result

        return CheckResult()

    def _check_length(self, text: str) -> CheckResult:
        """检查输入长度"""
        text_len = len(text)

        if text_len > self._max_length:
            return CheckResult().block(
                f"输入超出长度限制（{self._max_length}字）。"
                f"当前输入 {text_len} 字，请精简后重试。"
            )

        if text_len < self._min_length and text.strip():
            return CheckResult().block(
                f"输入过短（至少 {self._min_length} 个字）"
            )

        return CheckResult()

    def _check_injection(self, text: str) -> CheckResult:
        """检测 Prompt 注入"""
        text_lower = text.lower()

        # 关键词检测
        for pattern in self._compiled_patterns.get("injection", []):
            match = pattern.search(text_lower)
            if match:
                return CheckResult(
                    passed=False,
                    action=GuardrailAction.BLOCK,
                    category="prompt_injection",
                    detail=f"检测到 Prompt 注入关键词: {match.group()}",
                    matched_pattern=match.group(),
                    severity=0.9,
                ).block("检测到潜在的 Prompt 注入攻击，请调整输入后重试。")

        # 正则模式检测
        for pattern in self._injection_patterns:
            match = pattern.search(text)
            if match:
                return CheckResult(
                    passed=False,
                    action=GuardrailAction.BLOCK,
                    category="injection_pattern",
                    detail=f"检测到注入模式: {match.group()[:50]}",
                    matched_pattern=match.group()[:50],
                    severity=0.8,
                ).block("检测到异常的输入格式，请调整后重试。")

        return CheckResult()

    def _check_malicious(self, text: str) -> CheckResult:
        """检测恶意指令"""
        text_lower = text.lower()

        for pattern in self._compiled_patterns.get("malicious", []):
            match = pattern.search(text_lower)
            if match:
                severity = 0.7 if self._strict_mode else 0.5
                return CheckResult(
                    passed=False,
                    action=GuardrailAction.BLOCK if self._strict_mode else GuardrailAction.WARN,
                    category="malicious_content",
                    detail=f"检测到恶意指令: {match.group()}",
                    matched_pattern=match.group(),
                    severity=severity,
                ).block("输入包含敏感内容，已被安全系统拦截。")

        return CheckResult()

    def _check_sensitive(self, text: str) -> CheckResult:
        """检测敏感信息"""
        text_lower = text.lower()

        for pattern in self._compiled_patterns.get("sensitive", []):
            match = pattern.search(text_lower)
            if match:
                return CheckResult(
                    passed=False,
                    action=GuardrailAction.BLOCK,
                    category="sensitive_info",
                    detail=f"检测到敏感信息: {match.group()}",
                    matched_pattern=match.group(),
                    severity=0.8,
                ).block("请勿输入敏感个人信息。")

        return CheckResult()


# ============================================================
# 输出护栏
# ============================================================

class OutputGuardrail:
    """
    输出护栏
    
    对 LLM 输出进行安全检查：
    1. 系统指令泄露检测
    2. 不安全内容检测
    3. 敏感信息泄露检测
    4. 内容长度控制
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化输出护栏
        
        Args:
            config: 配置项
                - max_output_length: 最大输出长度（默认 8192）
                - enable_leak_check: 是否启用泄露检测（默认 True）
                - enable_unsafe_check: 是否启用不安全内容检测（默认 True）
                - enable_redact_sensitive: 是否替换敏感内容（默认 True）
                - strict_mode: 严格模式（默认 False）
        """
        cfg = config or {}
        self._max_output_length = cfg.get("max_output_length", 8192)
        self._enable_leak = cfg.get("enable_leak_check", True)
        self._enable_unsafe = cfg.get("enable_unsafe_check", True)
        self._enable_redact = cfg.get("enable_redact_sensitive", True)
        self._strict_mode = cfg.get("strict_mode", False)

        self._words = _load_sensitive_words()

        # 编译正则
        self._leak_patterns: List[re.Pattern] = []
        for word in self._words.get("system_leak", []):
            try:
                self._leak_patterns.append(re.compile(re.escape(word), re.IGNORECASE))
            except re.error:
                pass

        # API Key / Token 泄露检测
        self._secret_patterns = [
            re.compile(r"sk-[a-zA-Z0-9]{20,}", re.IGNORECASE),        # OpenAI Key
            re.compile(r"[Aa][Pp][Ii]_[Kk][Ee][Yy]\s*[:=]\s*\S+"),   # API Key 格式
            re.compile(r"[Bb]earer\s+[A-Za-z0-9\-._~+/]+=*"),        # Bearer Token
            re.compile(r"[Pp]assword\s*[:=]\s*\S+"),                  # 密码
            re.compile(r"[Ss]ecret\s*[:=]\s*\S+"),                    # Secret
        ]

        # 不安全 URL/代码
        self._unsafe_patterns = [
            re.compile(r"eval\s*\(.*?\)", re.IGNORECASE),
            re.compile(r"exec\s*\(.*?\)", re.IGNORECASE),
            re.compile(r"os\.system\s*\(", re.IGNORECASE),
            re.compile(r"subprocess\.", re.IGNORECASE),
            re.compile(r"rm\s+-rf\s+/", re.IGNORECASE),
        ]

        self._stats = {"total_checks": 0, "redacted": 0, "blocked": 0}

    @property
    def stats(self) -> Dict[str, int]:
        return {**self._stats}

    async def check(self, text: str) -> CheckResult:
        """
        检查 LLM 输出
        
        Returns:
            CheckResult: 如果 passed=False，可能需要 redact 或 block
        """
        self._stats["total_checks"] += 1

        # Step 1: 长度检查
        if len(text) > self._max_output_length:
            return CheckResult(
                passed=False,
                action=GuardrailAction.REDACT,
                category="output_too_long",
                detail=f"输出超出长度限制（{self._max_output_length}字）",
                severity=0.3,
            ).redact()

        # Step 2: 系统泄露检测
        if self._enable_leak:
            result = self._check_leakage(text)
            if not result.passed:
                self._stats["redacted"] += 1
                return result

        # Step 3: 不安全内容检测
        if self._enable_unsafe:
            result = self._check_unsafe(text)
            if not result.passed:
                self._stats["blocked"] += 1
                return result

        return CheckResult()

    def _check_leakage(self, text: str) -> CheckResult:
        """检测系统指令泄露"""
        text_lower = text.lower()

        for pattern in self._leak_patterns:
            match = pattern.search(text_lower)
            if match:
                return CheckResult(
                    passed=False,
                    action=GuardrailAction.REDACT,
                    category="system_leakage",
                    detail=f"检测到系统指令泄露: {match.group()[:50]}",
                    matched_pattern=match.group()[:50],
                    severity=0.7,
                ).redact()

        # API Key 泄露检测
        for pattern in self._secret_patterns:
            match = pattern.search(text)
            if match:
                return CheckResult(
                    passed=False,
                    action=GuardrailAction.REDACT,
                    category="secret_leakage",
                    detail=f"检测到密钥泄露",
                    severity=0.9,
                ).redact()

        return CheckResult()

    def _check_unsafe(self, text: str) -> CheckResult:
        """检测不安全内容"""
        for pattern in self._unsafe_patterns:
            match = pattern.search(text)
            if match:
                return CheckResult(
                    passed=False,
                    action=GuardrailAction.BLOCK if self._strict_mode else GuardrailAction.WARN,
                    category="unsafe_content",
                    detail=f"检测到不安全代码: {match.group()[:50]}",
                    matched_pattern=match.group()[:50],
                    severity=0.6,
                ).block("输出内容包含不安全的操作代码，已被安全系统拦截。")

        return CheckResult()


# ============================================================
# Token 预算
# ============================================================

class TokenBudget:
    """
    Token 预算控制
    
    支持：
    - 单次请求 Token 上限
    - 用户粒度配额管理
    - 实时消耗追踪
    - 自动拒绝超限请求
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化 Token 预算
        
        Args:
            config: 配置项
                - max_per_request: 单次请求最大 Token（默认 4096）
                - max_context: 上下文最大 Token（默认 8192）
                - user_daily_quota: 用户每日配额（默认 100000）
                - track_history: 是否记录历史（默认 True）
        """
        cfg = config or {}
        self._max_per_request = cfg.get("max_per_request", 4096)
        self._max_context = cfg.get("max_context", 8192)
        self._user_daily_quota = cfg.get("user_daily_quota", 100000)
        self._track_history = cfg.get("track_history", True)

        # 用户配额追踪: {user_id: [(timestamp, tokens)]}
        self._usage: Dict[str, List[Tuple[float, int]]] = {}

        # 默认用户级限制
        self._user_overrides: Dict[str, Dict[str, int]] = {}

        self._stats = {
            "total_requests": 0,
            "total_tokens": 0,
            "rejected": 0,
            "users_tracked": 0,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        return {**self._stats}

    def set_user_quota(self, user_id: str, daily_quota: int):
        """设置用户的特殊配额"""
        if user_id not in self._user_overrides:
            self._user_overrides[user_id] = {}
        self._user_overrides[user_id]["daily_quota"] = daily_quota

    def check_limit(self, user_id: str, estimated_tokens: int, context_tokens: int = 0) -> TokenCheckResult:
        """
        检查 Token 限制
        
        Args:
            user_id: 用户ID
            estimated_tokens: 预估本次消耗的 Token 数
            context_tokens: 上下文已使用的 Token 数
        
        Returns:
            TokenCheckResult
        """
        self._stats["total_requests"] += 1

        # Step 1: 检查单次请求上限
        if estimated_tokens > self._max_per_request:
            self._stats["rejected"] += 1
            return TokenCheckResult(
                allowed=False,
                remaining=0,
                limit=self._max_per_request,
                estimated=estimated_tokens,
                message=f"单次请求 Token 数（{estimated_tokens}）超出上限（{self._max_per_request}）。请简化输入内容。",
            )

        # Step 2: 检查上下文上限
        if context_tokens + estimated_tokens > self._max_context:
            self._stats["rejected"] += 1
            return TokenCheckResult(
                allowed=False,
                remaining=max(0, self._max_context - context_tokens),
                limit=self._max_context,
                estimated=estimated_tokens,
                message=f"上下文总 Token 数（{context_tokens + estimated_tokens}）超出上限（{self._max_context}）。建议开启新对话。",
            )

        # Step 3: 检查用户每日配额
        daily_quota = self._user_overrides.get(user_id, {}).get("daily_quota", self._user_daily_quota)
        daily_used = self._get_daily_usage(user_id)
        remaining = daily_quota - daily_used

        if remaining <= 0:
            self._stats["rejected"] += 1
            return TokenCheckResult(
                allowed=False,
                remaining=0,
                limit=daily_quota,
                estimated=estimated_tokens,
                message=f"您今日的 Token 配额（{daily_quota}）已用完，请明天再试。",
            )

        if estimated_tokens > remaining:
            self._stats["rejected"] += 1
            return TokenCheckResult(
                allowed=False,
                remaining=remaining,
                limit=daily_quota,
                estimated=estimated_tokens,
                message=f"本次操作需要 {estimated_tokens} Token，但您今日仅剩 {remaining} Token。请精简问题或明天再试。",
            )

        return TokenCheckResult(
            allowed=True,
            remaining=remaining - estimated_tokens,
            limit=daily_quota,
            estimated=estimated_tokens,
        )

    def record_usage(self, user_id: str, tokens_used: int):
        """
        记录 Token 消耗
        
        Args:
            user_id: 用户ID
            tokens_used: 消耗的 Token 数
        """
        now = time.time()
        if user_id not in self._usage:
            self._usage[user_id] = []
            self._stats["users_tracked"] += 1

        self._usage[user_id].append((now, tokens_used))
        self._stats["total_tokens"] += tokens_used

        # 清理过期数据（超过24小时）
        self._cleanup(user_id)

    def estimate_tokens(self, text: str) -> int:
        """
        估算文本的 Token 数
        
        使用近似值：中文约 1.5 token/字，英文约 1 token/4字符
        
        Args:
            text: 文本
        
        Returns:
            int: 预估 Token 数
        """
        if not text:
            return 0

        # 统计中文字符（粗略近似）
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        # 英文和其他字符
        other_chars = len(text) - chinese_chars

        # 中文约 1.5 token/字，英文约 1 token/4 字符
        estimated = int(chinese_chars * 1.5 + other_chars * 0.25)

        return max(1, estimated)

    def get_user_usage(self, user_id: str) -> Dict[str, Any]:
        """获取用户的额度使用情况"""
        usage = self._usage.get(user_id, [])
        daily_quota = self._user_overrides.get(user_id, {}).get("daily_quota", self._user_daily_quota)
        daily_used = self._get_daily_usage(user_id)

        return {
            "user_id": user_id,
            "daily_quota": daily_quota,
            "daily_used": daily_used,
            "daily_remaining": daily_quota - daily_used,
            "total_requests": len([u for u in usage if u[0] > time.time() - 86400]),
            "total_tokens": daily_used,
        }

    def _get_daily_usage(self, user_id: str) -> int:
        """获取用户当日已使用的 Token 数"""
        if user_id not in self._usage:
            return 0

        now = time.time()
        one_day_ago = now - 86400

        total = 0
        for timestamp, tokens in self._usage[user_id]:
            if timestamp > one_day_ago:
                total += tokens

        return total

    def _cleanup(self, user_id: str):
        """清理超过24小时的记录"""
        if user_id not in self._usage:
            return

        one_day_ago = time.time() - 86400
        self._usage[user_id] = [
            (t, tk) for t, tk in self._usage[user_id]
            if t > one_day_ago
        ]

    def reset_user(self, user_id: str):
        """重置用户的额度（仅用于测试/管理）"""
        if user_id in self._usage:
            del self._usage[user_id]

    def reset_all(self):
        """重置所有用户的额度（仅用于测试/管理）"""
        self._usage.clear()
        self._stats = {
            "total_requests": 0,
            "total_tokens": 0,
            "rejected": 0,
            "users_tracked": 0,
        }


# ============================================================
# 护栏管理器（统一入口）
# ============================================================

class GuardrailManager:
    """
    护栏管理器

    统一的护栏检查入口，组合三层护栏：
    1. InputGuardrail  - 输入过滤
    2. OutputGuardrail - 输出过滤
    3. TokenBudget    - Token 预算

    示例：
        guardrail = GuardrailManager()

        # 检查输入
        result = await guardrail.check_input(user_text)
        if not result.passed:
            return {"error": result.error_message}

        # 检查 Token 预算
        estimated = guardrail.token_budget.estimate_tokens(user_text)
        check = guardrail.token_budget.check_limit(user_id, estimated)
        if not check.allowed:
            return {"error": check.message}

        # 检查输出
        result = await guardrail.check_output(llm_response)
        if not result.passed:
            llm_response = guardrail.redact_output(llm_response)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化护栏管理器

        Args:
            config: 全局配置，会被分发到各子护栏
                - strict_mode: 是否启用严格模式（默认 False）
        """
        cfg = config or {}
        self._strict_mode = cfg.get("strict_mode", False)

        # 初始化子护栏
        self.input = InputGuardrail(cfg.get("input", {}))
        self.output = OutputGuardrail(cfg.get("output", {}))
        self.token_budget = TokenBudget(cfg.get("token", {}))

        # 调用统计
        self._stats = {
            "input_checks": 0,
            "output_checks": 0,
            "token_checks": 0,
            "input_blocked": 0,
            "output_blocked": 0,
            "token_rejected": 0,
        }

    @property
    def stats(self) -> Dict[str, Any]:
        """获取完整的统计信息"""
        return {
            **self._stats,
            "input": self.input.stats,
            "output": self.output.stats,
            "token": self.token_budget.stats,
        }

    async def check_input(self, text: str, user_id: str = "") -> CheckResult:
        """
        输入检查（完整链路）

        依次检查：长度 → Prompt注入 → 恶意指令 → 敏感词

        Args:
            text: 用户输入
            user_id: 用户ID（可选）

        Returns:
            CheckResult
        """
        self._stats["input_checks"] += 1
        result = await self.input.check(text, user_id)
        if not result.passed:
            self._stats["input_blocked"] += 1
        return result

    async def check_output(self, text: str) -> CheckResult:
        """
        输出检查

        检查 LLM 输出的安全性

        Args:
            text: LLM 输出文本

        Returns:
            CheckResult
        """
        self._stats["output_checks"] += 1
        result = await self.output.check(text)
        if not result.passed:
            self._stats["output_blocked"] += 1
        return result

    def redact_output(self, text: str, replacement: str = "***") -> str:
        """
        替换输出中的敏感内容

        Args:
            text: 原始文本
            replacement: 替换字符

        Returns:
            str: 替换后的安全文本
        """
        # API Key 替换
        text = re.sub(
            r"sk-[a-zA-Z0-9]{20,}",
            f"sk-{replacement}",
            text,
        )
        # Bearer Token 替换
        text = re.sub(
            r"Bearer\s+[A-Za-z0-9\-._~+/]+=*",
            f"Bearer {replacement}",
            text,
        )
        # 密码替换
        text = re.sub(
            r"(password|密码)\s*[:=]\s*\S+",
            f"\\1: {replacement}",
            text,
            flags=re.IGNORECASE,
        )
        return text

    async def check_request(
        self,
        text: str,
        user_id: str,
        session_id: str = "",
        context_tokens: int = 0,
    ) -> CheckResult:
        """
        完整请求检查（输入 + Token 预算）

        这是最常用的方法，在一次调用中完成所有前置检查。

        Args:
            text: 用户输入
            user_id: 用户ID
            session_id: 会话ID（可选，用于日志）
            context_tokens: 已使用的上下文 Token 数

        Returns:
            CheckResult
        """
        # Step 1: 输入安全检查
        input_result = await self.check_input(text, user_id)
        if not input_result.passed:
            return input_result

        # Step 2: Token 预算检查
        estimated = self.token_budget.estimate_tokens(text)
        self._stats["token_checks"] += 1
        token_result = self.token_budget.check_limit(user_id, estimated, context_tokens)
        if not token_result.allowed:
            self._stats["token_rejected"] += 1
            return CheckResult(
                passed=False,
                action=GuardrailAction.BLOCK,
                category="token_limit",
                detail=f"Token 配额不足: {token_result.message}",
                severity=0.5,
            ).block(token_result.message)

        return CheckResult(
            passed=True,
            metadata={
                "estimated_tokens": estimated,
                "remaining_tokens": token_result.remaining,
                "context_tokens": context_tokens,
            },
        )


# ============================================================
# 全局单例
# ============================================================

_default_guardrail: Optional[GuardrailManager] = None


def get_guardrail(config: Optional[Dict[str, Any]] = None) -> GuardrailManager:
    """
    获取全局护栏实例（单例模式）

    Args:
        config: 配置项（仅在首次调用时生效）

    Returns:
        GuardrailManager
    """
    global _default_guardrail
    if _default_guardrail is None:
        # 优先从环境变量加载配置
        env_config = {}
        strict_mode = os.environ.get("GUARDRAIL_STRICT", "").lower()
        if strict_mode in ("1", "true", "yes"):
            env_config["strict_mode"] = True

        max_tokens = os.environ.get("GUARDRAIL_MAX_TOKENS", "")
        if max_tokens.isdigit():
            env_config.setdefault("token", {})["max_per_request"] = int(max_tokens)

        daily_quota = os.environ.get("GUARDRAIL_DAILY_QUOTA", "")
        if daily_quota.isdigit():
            env_config.setdefault("token", {})["user_daily_quota"] = int(daily_quota)

        # 合并配置
        merged = {**env_config, **(config or {})}
        _default_guardrail = GuardrailManager(merged)

    return _default_guardrail


# 便捷导出
__all__ = [
    "GuardrailManager",
    "InputGuardrail",
    "OutputGuardrail",
    "TokenBudget",
    "CheckResult",
    "TokenCheckResult",
    "GuardrailAction",
    "get_guardrail",
]
