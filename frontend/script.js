const { createApp } = Vue;

createApp({
    data() {
        return {
            messages: [],
            userInput: '',
            isLoading: false,
            activeNav: 'newChat',
            abortController: null,
            sessionId: 'session_' + Date.now(),
            sessions: [],
            showHistorySidebar: false,
            isComposing: false,
            documents: [],
            documentsLoading: false,
            selectedFile: null,
            isUploading: false,
            uploadProgress: '',
            uploadSteps: [],
            uploadProgressCollapsed: false,
            activeUploadJobId: '',
            uploadPollTimer: null,
            deleteJobs: {},
            deletePollTimers: {},
            deleteRemoveTimers: {},
            token: localStorage.getItem('accessToken') || '',
            currentUser: null,
            authMode: 'login',
            authForm: {
                username: '',
                password: '',
                role: 'user',
                admin_code: ''
            },
            authLoading: false,
            agents: [],
            agentsLoading: false,
            memoryData: {
                total_memories: 0,
                semantic_memories: [],
                episodic_memories: [],
                procedural_memories: []
            },
            memoryLoading: false,
            memoryError: null,
            memoryFilter: 'all',
            memoryClearing: false,
            taskIdInput: '',
            taskData: null,
            taskError: null,
            taskQuerying: false,
            taskResuming: false,
            taskRecentTasks: [],

            // Agent Studio
            studioStats: { totalAgents: 0, onlineAgents: 0, totalExecutions: 0, avgTime: 0 },
            studioAgents: [],
            studioHistory: [],

            // Trace View
            traceTaskId: '',
            traceData: null,
            traceLoading: false,
            traceError: null,
            traceRecentTasks: [],

            // Plan Tree
            planTaskId: '',
            planData: null,
            planLoading: false,
            planError: null,
            planRecentTasks: [],
        };
    },
    computed: {
        isAuthenticated() {
            return !!this.token && !!this.currentUser;
        },
        isAdmin() {
            return this.currentUser?.role === 'admin';
        },
        getFilteredMemories() {
            if (this.memoryFilter === 'all') {
                return [
                    ...this.memoryData.semantic_memories.map(m => ({...m, type: 'semantic'})),
                    ...this.memoryData.episodic_memories.map(m => ({...m, type: 'episodic'}))
                ];
            } else if (this.memoryFilter === 'semantic') {
                return this.memoryData.semantic_memories.map(m => ({...m, type: 'semantic'}));
            } else if (this.memoryFilter === 'episodic') {
                return this.memoryData.episodic_memories.map(m => ({...m, type: 'episodic'}));
            }
            return [];
        }
    },
    async mounted() {
        this.configureMarked();
        if (this.token) {
            try {
                await this.fetchMe();
            } catch (_) {
                this.handleLogout();
            }
        }
    },
    beforeUnmount() {
        this.stopUploadJobPolling();
        this.stopAllDeleteJobPolling();
        Object.values(this.deleteRemoveTimers).forEach(timer => clearTimeout(timer));
    },
    methods: {
        configureMarked() {
            marked.setOptions({
                highlight: function(code, lang) {
                    const language = hljs.getLanguage(lang) ? lang : 'plaintext';
                    return hljs.highlight(code, { language }).value;
                },
                langPrefix: 'hljs language-',
                breaks: true,
                gfm: true
            });
        },

        parseMarkdown(text) {
            return marked.parse(text);
        },

        escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        },

        authHeaders(extra = {}) {
            const headers = { ...extra };
            if (this.token) {
                headers.Authorization = `Bearer ${this.token}`;
            }
            return headers;
        },

        async authFetch(url, options = {}) {
            const opts = { ...options };
            opts.headers = this.authHeaders(opts.headers || {});
            const response = await fetch(url, opts);
            if (response.status === 401) {
                this.handleLogout();
                throw new Error('登录已过期，请重新登录');
            }
            return response;
        },

        async fetchMe() {
            const response = await this.authFetch('/auth/me');
            if (!response.ok) {
                throw new Error('认证失败');
            }
            this.currentUser = await response.json();
        },

        async handleAuthSubmit() {
            if (this.authLoading) return;
            const username = this.authForm.username.trim();
            const password = this.authForm.password.trim();
            if (!username || !password) {
                alert('用户名和密码不能为空');
                return;
            }

            this.authLoading = true;
            try {
                const endpoint = this.authMode === 'login' ? '/auth/login' : '/auth/register';
                const payload = {
                    username,
                    password
                };
                if (this.authMode === 'register') {
                    payload.role = this.authForm.role;
                    payload.admin_code = this.authForm.admin_code || null;
                }

                const response = await fetch(endpoint, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || '认证失败');
                }

                this.token = data.access_token;
                this.currentUser = { username: data.username, role: data.role };
                localStorage.setItem('accessToken', this.token);
                this.authForm.password = '';
                this.authForm.admin_code = '';
                this.messages = [];
                this.sessionId = 'session_' + Date.now();
                this.activeNav = 'newChat';
            } catch (error) {
                alert(error.message);
            } finally {
                this.authLoading = false;
            }
        },

        handleLogout() {
            this.token = '';
            this.currentUser = null;
            this.messages = [];
            this.sessions = [];
            this.documents = [];
            this.activeNav = 'newChat';
            this.showHistorySidebar = false;
            localStorage.removeItem('accessToken');
        },

        handleCompositionStart() {
            this.isComposing = true;
        },

        handleCompositionEnd() {
            this.isComposing = false;
        },

        handleKeyDown(event) {
            if (event.key === 'Enter' && !event.shiftKey && !this.isComposing) {
                event.preventDefault();
                this.handleSend();
            }
        },

        handleStop() {
            if (this.abortController) {
                this.abortController.abort();
            }
        },

        async handleSend() {
            if (!this.isAuthenticated) {
                alert('请先登录');
                return;
            }

            const text = this.userInput.trim();
            if (!text || this.isLoading || this.isComposing) return;

            this.messages.push({
                text: text,
                isUser: true,
            });

            this.userInput = '';
            this.$nextTick(() => {
                this.resetTextareaHeight();
                this.scrollToBottom();
            });

            this.isLoading = true;
            this.messages.push({
                text: '',
                isUser: false,
                isThinking: true,
                ragTrace: null,
                ragSteps: [],
                toolCalls: []
            });
            const botMsgIdx = this.messages.length - 1;

            this.abortController = new AbortController();

            try {
                const response = await this.authFetch('/api/chat/stream', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: text,
                        session_id: this.sessionId
                    }),
                    signal: this.abortController.signal,
                });

                if (!response.ok) throw new Error(`HTTP ${response.status}`);

                const reader = response.body.getReader();
                const decoder = new TextDecoder();

                let buffer = '';
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });

                    let eventEndIndex;
                    while ((eventEndIndex = buffer.indexOf('\n\n')) !== -1) {
                        const eventStr = buffer.slice(0, eventEndIndex);
                        buffer = buffer.slice(eventEndIndex + 2);

                        if (eventStr.startsWith('data: ')) {
                            const dataStr = eventStr.slice(6);
                            if (dataStr === '[DONE]') continue;
                            try {
                                const data = JSON.parse(dataStr);
                                if (data.type === 'content') {
                                    if (this.messages[botMsgIdx].isThinking) {
                                        this.messages[botMsgIdx].isThinking = false;
                                    }
                                    this.messages[botMsgIdx].text += data.content;
                                } else if (data.type === 'trace') {
                                    this.messages[botMsgIdx].ragTrace = data.rag_trace;
                                } else if (data.type === 'rag_step') {
                                    if (!this.messages[botMsgIdx].ragSteps) {
                                        this.messages[botMsgIdx].ragSteps = [];
                                    }
                                    this.messages[botMsgIdx].ragSteps.push(data.step);
                                } else if (data.type === 'tool_call') {
                                    if (!this.messages[botMsgIdx].toolCalls) {
                                        this.messages[botMsgIdx].toolCalls = [];
                                    }
                                    // 多Agent模式下 tool_call 的数据嵌套在 .call 中
                                    const callInfo = data.call || data;
                                    this.messages[botMsgIdx].toolCalls.push({
                                        tool_name: callInfo.tool_name || callInfo.name,
                                        args: callInfo.args,
                                        result: callInfo.result
                                    });
                                } else if (data.type === 'tool_calls') {
                                    if (!this.messages[botMsgIdx].toolCalls) {
                                        this.messages[botMsgIdx].toolCalls = [];
                                    }
                                    this.messages[botMsgIdx].toolCalls = [...this.messages[botMsgIdx].toolCalls, ...data.tool_calls];
                                } else if (data.type === 'error') {
                                    this.messages[botMsgIdx].isThinking = false;
                                    this.messages[botMsgIdx].text += `\n[Error: ${data.content || data.error}]`;
                                } else if (data.type === 'end') {
                                    // 多Agent流式结束标记，无需处理
                                } else if (data.type === 'start' || data.type === 'planning') {
                                    // 多Agent启动/规划事件：设置thinking状态
                                    if (this.messages[botMsgIdx].isThinking === false) {
                                        this.messages[botMsgIdx].isThinking = true;
                                    }
                                } else if (data.type === 'fallback') {
                                    // 多Agent回退事件：记录日志
                                    console.info('[Multi-Agent] fallback:', data.message);
                                } else if (data.type === 'node_completed') {
                                    // 多Agent节点完成事件：可选的进度显示，暂不处理
                                }
                            } catch (e) {
                                console.warn('SSE parse error:', e);
                            }
                        }
                    }
                    this.$nextTick(() => this.scrollToBottom());
                }

            } catch (error) {
                if (error.name === 'AbortError') {
                    this.messages[botMsgIdx].isThinking = false;
                    if (!this.messages[botMsgIdx].text) {
                        this.messages[botMsgIdx].text = '(已终止回答)';
                    } else {
                        this.messages[botMsgIdx].text += '\n\n_(回答已被终止)_';
                    }
                } else {
                    this.messages[botMsgIdx].isThinking = false;
                    this.messages[botMsgIdx].text = `喵呜... 出了点问题：${error.message}`;
                }
            } finally {
                this.isLoading = false;
                this.abortController = null;
                this.$nextTick(() => this.scrollToBottom());
            }
        },

        autoResize(event) {
            const textarea = event.target;
            textarea.style.height = 'auto';
            textarea.style.height = textarea.scrollHeight + 'px';
        },

        resetTextareaHeight() {
            if (this.$refs.textarea) {
                this.$refs.textarea.style.height = 'auto';
            }
        },

        scrollToBottom() {
            if (this.$refs.chatContainer) {
                this.$refs.chatContainer.scrollTop = this.$refs.chatContainer.scrollHeight;
            }
        },

        handleNewChat() {
            if (!this.isAuthenticated) return;
            this.messages = [];
            this.sessionId = 'session_' + Date.now();
            this.activeNav = 'newChat';
            this.showHistorySidebar = false;
        },

        handleClearChat() {
            if (confirm('确定要清空当前对话吗？喵？')) {
                this.messages = [];
            }
        },

        async handleHistory() {
            if (!this.isAuthenticated) return;
            this.activeNav = 'newChat';
            this.showHistorySidebar = true;
            try {
                const response = await this.authFetch('/sessions');
                if (!response.ok) {
                    throw new Error('Failed to load sessions');
                }
                const data = await response.json();
                this.sessions = data.sessions;
            } catch (error) {
                alert('加载历史记录失败：' + error.message);
            }
        },

        async loadSession(sessionId) {
            this.sessionId = sessionId;
            this.showHistorySidebar = false;
            this.activeNav = 'newChat';

            try {
                const response = await this.authFetch(`/sessions/${encodeURIComponent(sessionId)}`);
                if (!response.ok) {
                    throw new Error('Failed to load session messages');
                }
                const data = await response.json();
                this.messages = data.messages.map(msg => ({
                    text: msg.content,
                    isUser: msg.type === 'human',
                    ragTrace: msg.rag_trace || null
                }));

                this.$nextTick(() => {
                    this.scrollToBottom();
                });
            } catch (error) {
                alert('加载会话失败：' + error.message);
                this.messages = [];
            }
        },

        async deleteSession(sessionId) {
            if (!confirm(`确定要删除会话 "${sessionId}" 吗？`)) {
                return;
            }

            try {
                const response = await this.authFetch(`/sessions/${encodeURIComponent(sessionId)}`, {
                    method: 'DELETE'
                });

                const payload = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(payload.detail || 'Delete failed');
                }

                this.sessions = this.sessions.filter(s => s.session_id !== sessionId);

                if (this.sessionId === sessionId) {
                    this.messages = [];
                    this.sessionId = 'session_' + Date.now();
                    this.activeNav = 'newChat';
                }

                if (payload.message) {
                    alert(payload.message);
                }
            } catch (error) {
                alert('删除会话失败：' + error.message);
            }
        },

        handleSettings() {
            if (!this.isAdmin) {
                alert('仅管理员可访问文档管理');
                return;
            }
            this.activeNav = 'settings';
            this.showHistorySidebar = false;
            this.loadDocuments();
        },

        handleAgentList() {
            this.activeNav = 'agents';
            this.showHistorySidebar = false;
            this.loadAgents();
        },

        handleMemory() {
            this.activeNav = 'memory';
            this.showHistorySidebar = false;
            this.loadMemory('all');
        },

        handleTaskStatus() {
            console.log('[v20260622] handleTaskStatus - 新版已生效');
            this.activeNav = 'tasks';
            this.showHistorySidebar = false;
            this.taskData = null;
            this.taskError = null;
            this.taskIdInput = '';
            this.loadTaskRecentTasks();
        },

        handleTrace() {
            this.activeNav = 'trace';
            this.showHistorySidebar = false;
            this.traceTaskId = '';
            this.traceData = null;
            this.traceError = null;
            this.loadTraceRecentTasks();
        },

        handlePlanTree() {
            this.activeNav = 'plan-tree';
            this.showHistorySidebar = false;
            this.planTaskId = '';
            this.planData = null;
            this.planError = null;
            this.loadPlanRecentTasks();
        },

        async loadTraceRecentTasks() {
            try {
                const response = await this.authFetch('/api/tasks?limit=10');
                if (response.ok) {
                    const data = await response.json();
                    this.traceRecentTasks = data.tasks || [];
                } else {
                    this.traceRecentTasks = [];
                }
            } catch (err) {
                console.warn('加载最近任务失败:', err);
                this.traceRecentTasks = [];
            }
        },

        async loadPlanRecentTasks() {
            try {
                const response = await this.authFetch('/api/tasks?limit=10');
                if (response.ok) {
                    const data = await response.json();
                    this.planRecentTasks = data.tasks || [];
                } else {
                    this.planRecentTasks = [];
                }
            } catch (err) {
                console.warn('加载最近任务失败:', err);
                this.planRecentTasks = [];
            }
        },

        selectTraceTask(taskId) {
            this.traceTaskId = taskId;
            this.loadTrace();
        },

        selectPlanTask(taskId) {
            this.planTaskId = taskId;
            this.loadPlanTree();
        },

        async loadAgents() {
            this.agentsLoading = true;
            try {
                const response = await this.authFetch('/api/agents');
                if (!response.ok) {
                    throw new Error('加载智能体列表失败');
                }
                const data = await response.json();
                this.agents = data.agents || [];
            } catch (error) {
                console.error('加载智能体列表失败:', error);
                this.agents = [];
            } finally {
                this.agentsLoading = false;
            }
        },

        async loadMemory(filter = 'all') {
            if (!this.currentUser) return;
            this.memoryLoading = true;
            this.memoryError = null;
            this.memoryFilter = filter;

            try {
                const userId = this.currentUser.username;
                const response = await this.authFetch(
                    `/api/memory/${encodeURIComponent(userId)}?memory_type=${filter}`
                );
                if (!response.ok) {
                    throw new Error('加载记忆失败 (HTTP ' + response.status + ')');
                }
                const data = await response.json();
                this.memoryData = {
                    total_memories: data.total_memories || 0,
                    semantic_memories: data.semantic_memories || [],
                    episodic_memories: data.episodic_memories || [],
                    procedural_memories: data.procedural_memories || []
                };
            } catch (error) {
                console.error('加载记忆失败:', error);
                this.memoryError = error.message || '加载失败';
                this.memoryData = {
                    total_memories: 0,
                    semantic_memories: [],
                    episodic_memories: [],
                    procedural_memories: []
                };
            } finally {
                this.memoryLoading = false;
            }
        },

        async clearUserMemory() {
            if (!this.currentUser) return;
            if (!confirm('确定要清除你的所有记忆吗？此操作不可恢复。')) return;
            
            this.memoryClearing = true;
            try {
                const userId = this.currentUser.username;
                const response = await this.authFetch(`/api/memory/${encodeURIComponent(userId)}`, {
                    method: 'DELETE'
                });
                if (!response.ok) {
                    throw new Error('清除记忆失败');
                }
                alert('记忆已成功清除');
                this.loadMemory(this.memoryFilter);
            } catch (error) {
                console.error('清除记忆失败:', error);
                alert('清除记忆失败，请重试');
            } finally {
                this.memoryClearing = false;
            }
        },

        async loadTaskRecentTasks() {
            try {
                const response = await this.authFetch('/api/tasks?limit=20');
                if (response.ok) {
                    const data = await response.json();
                    this.taskRecentTasks = data.tasks || [];
                } else {
                    this.taskRecentTasks = [];
                }
            } catch (err) {
                console.warn('加载任务列表失败:', err);
                this.taskRecentTasks = [];
            }
        },

        selectTask(taskId) {
            this.taskIdInput = taskId;
            this.queryTaskStatus();
        },

        async queryTaskStatus() {
            if (!this.taskIdInput) return;
            this.taskQuerying = true;
            this.taskError = null;
            this.taskData = null;
            
            try {
                const response = await this.authFetch(`/api/tasks/${encodeURIComponent(this.taskIdInput)}`);
                if (!response.ok) {
                    if (response.status === 404) {
                        throw new Error('任务不存在，请检查任务ID是否正确');
                    }
                    throw new Error('查询任务状态失败');
                }
                this.taskData = await response.json();
            } catch (error) {
                console.error('查询任务状态失败:', error);
                this.taskError = error.message || '查询任务状态失败';
            } finally {
                this.taskQuerying = false;
            }
        },

        async resumeTask(taskId) {
            this.taskResuming = true;
            try {
                const response = await this.authFetch(`/api/tasks/${encodeURIComponent(taskId)}/resume`, {
                    method: 'POST'
                });
                if (!response.ok) {
                    throw new Error('恢复任务失败');
                }
                this.taskData = await response.json();
                alert('任务已恢复执行');
            } catch (error) {
                console.error('恢复任务失败:', error);
                alert('恢复任务失败，请重试');
            } finally {
                this.taskResuming = false;
            }
        },

        // ===== Agent Studio =====
        async handleAgentStudio() {
            this.activeNav = 'agent-studio';
            this.showHistorySidebar = false;
            try {
                // Load agents from API
                const response = await this.authFetch('/api/agents');
                if (response.ok) {
                    const data = await response.json();
                    this.studioAgents = data.agents || data || [];
                } else {
                    // Fallback: use existing agent data
                    this.studioAgents = this.agents.length ? this.agents : [
                        { name: 'knowledge_react_agent', status: 'idle', execution_count: 0, success_rate: 1 },
                        { name: 'analysis_plan_agent', status: 'idle', execution_count: 0, success_rate: 1 },
                        { name: 'document_plan_agent', status: 'idle', execution_count: 0, success_rate: 1 },
                    ];
                }
            } catch (err) {
                console.warn('Failed to load agents for studio, using defaults:', err);
                this.studioAgents = this.agents.length ? this.agents : [
                    { name: 'knowledge_react_agent', status: 'idle', execution_count: 0, success_rate: 1 },
                    { name: 'analysis_plan_agent', status: 'idle', execution_count: 0, success_rate: 1 },
                    { name: 'document_plan_agent', status: 'idle', execution_count: 0, success_rate: 1 },
                ];
            }

            // Calculate stats
            const total = this.studioAgents.length;
            const online = this.studioAgents.filter(a => a.status === 'idle' || a.status === 'busy').length;
            const execs = this.studioAgents.reduce((s, a) => s + (a.execution_count || 0), 0);
            const times = this.studioAgents.filter(a => a.avg_duration).map(a => a.avg_duration);
            const avg = times.length ? (times.reduce((s, v) => s + v, 0) / times.length).toFixed(1) : 0;

            this.studioStats = {
                totalAgents: total,
                onlineAgents: online,
                totalExecutions: execs,
                avgTime: avg,
            };

            // Load execution history
            try {
                const histResponse = await this.authFetch('/api/tasks?limit=10&include_history=true');
                if (histResponse.ok) {
                    const histData = await histResponse.json();
                    this.studioHistory = (histData.tasks || histData || []).map(t => ({
                        agent: t.agent_used || t.agent || '-',
                        query: t.goal || t.query || '-',
                        status: t.status || 'done',
                        duration: t.duration || t.total_duration || 0,
                        time: t.updated_at ? new Date(t.updated_at).toLocaleString() : '-',
                        tokens: t.total_tokens || t.tokens || '-',
                    }));
                }
            } catch (_) {
                this.studioHistory = [];
            }
        },

        // ===== Trace View =====
        async loadTrace() {
            if (!this.traceTaskId) return;
            this.traceLoading = true;
            this.traceError = null;
            this.traceData = null;

            try {
                const response = await this.authFetch(`/api/tasks/${encodeURIComponent(this.traceTaskId)}?include_history=true`);
                if (!response.ok) throw new Error('未找到该任务的执行轨迹');
                const data = await response.json();

                // Transform task data into trace format
                const stateData = data.state_data || data;
                this.traceData = {
                    total_duration: data.duration || data.total_duration,
                    total_tokens: data.total_tokens,
                    steps: this._extractSteps(stateData),
                };
            } catch (err) {
                this.traceError = err.message;
            } finally {
                this.traceLoading = false;
            }
        },

        _extractSteps(stateData) {
            if (!stateData) return [];
            // Try different step formats from agent state
            let steps = stateData.steps || stateData.subtasks || stateData.completed || [];
            if (stateData.plan) {
                try {
                    const plan = typeof stateData.plan === 'string' ? JSON.parse(stateData.plan) : stateData.plan;
                    steps = Array.isArray(plan) ? plan : (plan.steps || plan.subtasks || []);
                } catch (_) {}
            }
            if (!steps.length && stateData.current_step) {
                // Generate synthetic steps from current_step
                steps = [];
                for (let i = 1; i <= (stateData.total_steps || stateData.current_step); i++) {
                    steps.push({
                        title: `步骤 ${i}`,
                        status: i < stateData.current_step ? 'completed' : (i === stateData.current_step ? 'running' : 'pending'),
                    });
                }
            }
            return steps.map((s, i) => ({
                ...s,
                _expanded: i === 0, // Expand first step by default
            }));
        },

        // ===== Plan Tree =====
        async loadPlanTree() {
            if (!this.planTaskId) return;
            this.planLoading = true;
            this.planError = null;
            this.planData = null;

            try {
                const response = await this.authFetch(`/api/tasks/${encodeURIComponent(this.planTaskId)}`);
                if (!response.ok) throw new Error('未找到该任务的规划');
                const data = await response.json();

                const stateData = data.state_data || data;
                const planSubtasks = this._extractSubtasks(stateData);

                this.planData = {
                    goal: data.goal || stateData.goal || '',
                    title: data.title || stateData.title || '',
                    total: planSubtasks.length,
                    completed: planSubtasks.filter(s => s.status === 'completed').length,
                    in_progress: planSubtasks.filter(s => s.status === 'running' || s.status === 'in_progress').length,
                    progress: data.progress || stateData.progress || Math.round((planSubtasks.filter(s => s.status === 'completed').length / Math.max(planSubtasks.length, 1)) * 100),
                    subtasks: planSubtasks,
                    steps: planSubtasks,
                };
            } catch (err) {
                this.planError = err.message;
            } finally {
                this.planLoading = false;
            }
        },

        _extractSubtasks(stateData) {
            if (!stateData) return [];
            let steps = stateData.steps || stateData.subtasks || [];
            if (stateData.plan) {
                try {
                    const plan = typeof stateData.plan === 'string' ? JSON.parse(stateData.plan) : stateData.plan;
                    steps = Array.isArray(plan) ? plan : (plan.steps || plan.subtasks || []);
                } catch (_) {}
            }
            if (!steps.length && stateData.current_step) {
                for (let i = 1; i <= (stateData.total_steps || stateData.current_step); i++) {
                    steps.push({
                        title: `步骤 ${i}`,
                        status: i < stateData.current_step ? 'completed' : (i === stateData.current_step ? 'running' : 'pending'),
                    });
                }
            }
            return steps;
        },

        // ===== Helpers =====
        getTraceIcon(status) {
            const icons = {
                completed: 'fa-check-circle',
                running: 'fa-spinner fa-spin',
                in_progress: 'fa-spinner fa-spin',
                failed: 'fa-times-circle',
                paused: 'fa-pause-circle',
                pending: 'fa-circle',
            };
            return icons[status] || 'fa-circle';
        },

        getPlanNodeIcon(status) {
            const icons = {
                completed: 'fa-check-circle',
                running: 'fa-spinner fa-spin',
                in_progress: 'fa-spinner fa-spin',
                failed: 'fa-times-circle',
                paused: 'fa-pause-circle',
                pending: 'fa-clock',
            };
            return icons[status] || 'fa-clock';
        },

        truncate(text, maxLen = 100) {
            if (!text || typeof text !== 'string') return '';
            return text.length > maxLen ? text.slice(0, maxLen) + '...' : text;
        },

        getAgentColor(agentName) {
            const colors = {
                'knowledge_react_agent': '#667eea',
                'analysis_plan_agent': '#f093fb',
                'document_plan_agent': '#4facfe'
            };
            return colors[agentName] || '#a8edea';
        },

        getAgentIcon(agentName) {
            const icons = {
                'knowledge_react_agent': 'fas fa-book-reader',
                'analysis_plan_agent': 'fas fa-chart-line',
                'document_plan_agent': 'fas fa-file-alt'
            };
            return icons[agentName] || 'fas fa-robot';
        },

        getAgentDisplayName(agentName) {
            const names = {
                'knowledge_react_agent': '知识库专家',
                'analysis_plan_agent': '数据分析专家',
                'document_plan_agent': '文档处理专家'
            };
            return names[agentName] || agentName.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
        },

        getAgentDescription(agentName) {
            const descriptions = {
                'knowledge_react_agent': '基于你的文档知识库进行问答，擅长快速检索和生成相关答案。支持PDF、Word、Excel等多种文档格式。',
                'analysis_plan_agent': '擅长处理复杂的数据分析任务，能够自动制定执行计划、分步骤分析数据并给出洞察和建议。',
                'document_plan_agent': '处理长文档任务的专家，包括摘要生成、多文档对比分析、信息提取等，支持复杂的文档处理流程。'
            };
            return descriptions[agentName] || '智能Agent，提供专业的任务处理能力。';
        },

        getAgentStatusText(status) {
            const statusMap = {
                'idle': '空闲',
                'working': '工作中',
                'error': '异常',
                'busy': '忙碌'
            };
            return statusMap[status] || status || '未知';
        },

        getTaskStatusText(status) {
            const statusMap = {
                'pending': '等待中',
                'in_progress': '执行中',
                'completed': '已完成',
                'paused': '已暂停',
                'failed': '执行失败',
                'resumed': '已恢复'
            };
            return statusMap[status] || status || '未知状态';
        },

        formatTaskTime(timeStr) {
            if (!timeStr) return '-';
            try {
                const date = new Date(timeStr);
                return date.toLocaleString('zh-CN');
            } catch {
                return timeStr;
            }
        },

        mergeDocumentsWithActiveDeletes(nextDocuments) {
            const merged = Array.isArray(nextDocuments) ? [...nextDocuments] : [];
            Object.keys(this.deleteJobs).forEach(filename => {
                const job = this.deleteJobs[filename];
                if (!job || job.status === 'failed') return;
                const exists = merged.some(doc => doc.filename === filename);
                if (!exists) {
                    const currentDoc = this.documents.find(doc => doc.filename === filename);
                    if (currentDoc) {
                        merged.push(currentDoc);
                    }
                }
            });
            return merged;
        },

        async loadDocuments() {
            this.documentsLoading = true;
            try {
                const response = await this.authFetch('/documents');
                if (!response.ok) {
                    const data = await response.json().catch(() => ({}));
                    throw new Error(data.detail || 'Failed to load documents');
                }
                const data = await response.json();
                this.documents = this.mergeDocumentsWithActiveDeletes(data.documents);
            } catch (error) {
                alert('加载文档列表失败：' + error.message);
            } finally {
                this.documentsLoading = false;
            }
        },

        handleFileSelect(event) {
            const files = event.target.files;
            if (files && files.length > 0) {
                this.selectedFile = files[0];
                this.uploadProgress = '';
                this.uploadSteps = this.createUploadSteps();
                this.uploadProgressCollapsed = false;
                this.activeUploadJobId = '';
            }
        },

        createUploadSteps() {
            return [
                { key: 'upload', label: '文档上传', percent: 0, status: 'pending', message: '' },
                { key: 'cleanup', label: '清理旧版本', percent: 0, status: 'pending', message: '' },
                { key: 'parse', label: '解析与分块', percent: 0, status: 'pending', message: '' },
                { key: 'parent_store', label: '父级分块入库', percent: 0, status: 'pending', message: '' },
                { key: 'vector_store', label: '向量化入库', percent: 0, status: 'pending', message: '' },
            ];
        },

        updateUploadStep(key, percent, status = 'running', message = '') {
            if (!this.uploadSteps.length) {
                this.uploadSteps = this.createUploadSteps();
            }
            const idx = this.uploadSteps.findIndex(step => step.key === key);
            if (idx === -1) return;
            this.uploadSteps[idx] = {
                ...this.uploadSteps[idx],
                percent: Math.max(0, Math.min(100, Math.round(percent || 0))),
                status,
                message
            };
        },

        uploadFileWithProgress(file) {
            return new Promise((resolve, reject) => {
                const xhr = new XMLHttpRequest();
                const formData = new FormData();
                formData.append('file', file);

                xhr.open('POST', '/documents/upload/async');
                const headers = this.authHeaders();
                Object.entries(headers).forEach(([key, value]) => xhr.setRequestHeader(key, value));

                xhr.upload.onprogress = (event) => {
                    if (!event.lengthComputable) return;
                    const percent = Math.round((event.loaded / event.total) * 100);
                    this.updateUploadStep('upload', percent, 'running', `已上传 ${percent}%`);
                };

                xhr.onload = () => {
                    if (xhr.status === 401) {
                        this.handleLogout();
                        reject(new Error('登录已过期，请重新登录'));
                        return;
                    }

                    let data = {};
                    try {
                        data = JSON.parse(xhr.responseText || '{}');
                    } catch (e) {
                        reject(new Error('上传响应解析失败'));
                        return;
                    }

                    if (xhr.status < 200 || xhr.status >= 300) {
                        reject(new Error(data.detail || `HTTP ${xhr.status}`));
                        return;
                    }

                    this.updateUploadStep('upload', 100, 'completed', '文档上传完成');
                    resolve(data);
                };

                xhr.onerror = () => reject(new Error('上传请求失败'));
                xhr.onabort = () => reject(new Error('上传已取消'));
                xhr.send(formData);
            });
        },

        syncUploadJob(job) {
            this.activeUploadJobId = job.job_id;
            this.uploadProgress = job.message || '';
            if (Array.isArray(job.steps)) {
                this.uploadSteps = job.steps.map(step => ({
                    key: step.key,
                    label: step.label,
                    percent: step.percent,
                    status: step.status,
                    message: step.message || ''
                }));
            }
            // 入库成功后自动收起步骤明细，保留摘要供用户再次展开查看。
            if (job.status === 'completed') {
                this.uploadProgressCollapsed = true;
            }
        },

        toggleUploadProgressCollapsed() {
            this.uploadProgressCollapsed = !this.uploadProgressCollapsed;
        },

        stopUploadJobPolling() {
            if (this.uploadPollTimer) {
                clearInterval(this.uploadPollTimer);
                this.uploadPollTimer = null;
            }
        },

        startUploadJobPolling(jobId) {
            this.stopUploadJobPolling();

            const poll = async () => {
                try {
                    const response = await this.authFetch(`/documents/upload/jobs/${encodeURIComponent(jobId)}`);
                    if (!response.ok) {
                        const error = await response.json().catch(() => ({}));
                        throw new Error(error.detail || 'Failed to load upload job');
                    }

                    const job = await response.json();
                    this.syncUploadJob(job);

                    if (job.status === 'completed') {
                        this.stopUploadJobPolling();
                        this.isUploading = false;
                        this.selectedFile = null;
                        if (this.$refs.fileInput) {
                            this.$refs.fileInput.value = '';
                        }
                        await this.loadDocuments();
                    } else if (job.status === 'failed') {
                        this.stopUploadJobPolling();
                        this.isUploading = false;
                    }
                } catch (error) {
                    this.uploadProgress = '进度查询失败：' + error.message;
                    this.stopUploadJobPolling();
                    this.isUploading = false;
                }
            };

            poll();
            this.uploadPollTimer = setInterval(poll, 1000);
        },

        async uploadDocument() {
            if (!this.selectedFile) {
                alert('请先选择文件');
                return;
            }

            this.isUploading = true;
            this.uploadProgress = '正在上传...';
            this.uploadSteps = this.createUploadSteps();
            this.uploadProgressCollapsed = false;
            this.updateUploadStep('upload', 0, 'running', '准备上传');

            try {
                const data = await this.uploadFileWithProgress(this.selectedFile);
                this.uploadProgress = data.message;
                this.activeUploadJobId = data.job_id;
                this.startUploadJobPolling(data.job_id);
            } catch (error) {
                this.updateUploadStep('upload', 100, 'failed', error.message);
                this.uploadProgress = '上传失败：' + error.message;
                this.isUploading = false;
            }
        },

        createDeleteSteps() {
            return [
                { key: 'prepare', label: '准备删除', percent: 0, status: 'pending', message: '' },
                { key: 'bm25', label: '同步 BM25 统计', percent: 0, status: 'pending', message: '' },
                { key: 'milvus', label: '删除向量数据', percent: 0, status: 'pending', message: '' },
                { key: 'parent_store', label: '删除父级分块', percent: 0, status: 'pending', message: '' },
            ];
        },

        isDeletingDocument(filename) {
            const job = this.deleteJobs[filename];
            return job && job.status === 'running';
        },

        isDeleteActionLocked(filename) {
            const job = this.deleteJobs[filename];
            return job && (job.status === 'running' || job.status === 'completed');
        },

        getDeleteButtonIcon(filename) {
            const job = this.deleteJobs[filename];
            if (job?.status === 'running') return 'fas fa-spinner fa-spin';
            if (job?.status === 'completed') return 'fas fa-check';
            return 'fas fa-trash';
        },

        setDeleteJob(filename, nextJob) {
            this.deleteJobs = {
                ...this.deleteJobs,
                [filename]: {
                    ...(this.deleteJobs[filename] || {}),
                    ...nextJob
                }
            };
        },

        syncDeleteJob(filename, job) {
            const current = this.deleteJobs[filename] || {};
            // 后端返回统一的步骤结构，前端只负责同步到当前文档行内卡片。
            this.setDeleteJob(filename, {
                jobId: job.job_id,
                status: job.status,
                message: job.message || '',
                collapsed: job.status === 'completed' ? true : Boolean(current.collapsed),
                steps: Array.isArray(job.steps) ? job.steps.map(step => ({
                    key: step.key,
                    label: step.label,
                    percent: step.percent,
                    status: step.status,
                    message: step.message || ''
                })) : this.createDeleteSteps()
            });
        },

        toggleDeleteJobCollapsed(filename) {
            const job = this.deleteJobs[filename];
            if (!job) return;
            this.setDeleteJob(filename, { collapsed: !job.collapsed });
        },

        stopDeleteJobPolling(filename) {
            const timer = this.deletePollTimers[filename];
            if (!timer) return;
            clearInterval(timer);
            const { [filename]: _removed, ...rest } = this.deletePollTimers;
            this.deletePollTimers = rest;
        },

        stopAllDeleteJobPolling() {
            Object.keys(this.deletePollTimers).forEach(filename => this.stopDeleteJobPolling(filename));
        },

        clearDeleteRemovalTimer(filename) {
            const timer = this.deleteRemoveTimers[filename];
            if (!timer) return;
            clearTimeout(timer);
            const { [filename]: _removed, ...rest } = this.deleteRemoveTimers;
            this.deleteRemoveTimers = rest;
        },

        scheduleDeletedDocumentRemoval(filename) {
            this.clearDeleteRemovalTimer(filename);
            // 删除完成后先保留 3 秒摘要，再从当前列表移除并刷新后端状态。
            const timer = setTimeout(async () => {
                this.documents = this.documents.filter(doc => doc.filename !== filename);
                const { [filename]: _job, ...jobs } = this.deleteJobs;
                const { [filename]: _timer, ...timers } = this.deleteRemoveTimers;
                this.deleteJobs = jobs;
                this.deleteRemoveTimers = timers;
                await this.loadDocuments();
            }, 3000);
            this.deleteRemoveTimers = {
                ...this.deleteRemoveTimers,
                [filename]: timer
            };
        },

        startDeleteJobPolling(filename, jobId) {
            this.stopDeleteJobPolling(filename);

            const poll = async () => {
                try {
                    const response = await this.authFetch(`/documents/delete/jobs/${encodeURIComponent(jobId)}`);
                    if (!response.ok) {
                        const error = await response.json().catch(() => ({}));
                        throw new Error(error.detail || 'Failed to load delete job');
                    }

                    const job = await response.json();
                    this.syncDeleteJob(filename, job);

                    if (job.status === 'completed') {
                        this.stopDeleteJobPolling(filename);
                        this.scheduleDeletedDocumentRemoval(filename);
                    } else if (job.status === 'failed') {
                        this.stopDeleteJobPolling(filename);
                    }
                } catch (error) {
                    this.setDeleteJob(filename, {
                        status: 'failed',
                        message: '删除进度查询失败：' + error.message,
                        collapsed: false,
                        steps: this.deleteJobs[filename]?.steps || this.createDeleteSteps()
                    });
                    this.stopDeleteJobPolling(filename);
                }
            };

            poll();
            this.deletePollTimers = {
                ...this.deletePollTimers,
                [filename]: setInterval(poll, 1000)
            };
        },

        async deleteDocument(filename) {
            if (this.isDeletingDocument(filename)) {
                return;
            }
            if (!confirm(`确定要删除文档 "${filename}" 吗？这将同时删除 Milvus 中的所有相关向量。`)) {
                return;
            }

            this.clearDeleteRemovalTimer(filename);
            this.setDeleteJob(filename, {
                status: 'running',
                message: '正在提交删除任务...',
                collapsed: false,
                steps: this.createDeleteSteps().map(step => (
                    step.key === 'prepare'
                        ? { ...step, percent: 1, status: 'running', message: '正在提交删除任务' }
                        : step
                ))
            });

            try {
                const response = await this.authFetch(`/documents/delete/async/${encodeURIComponent(filename)}`, {
                    method: 'DELETE'
                });

                if (!response.ok) {
                    const error = await response.json().catch(() => ({}));
                    throw new Error(error.detail || 'Delete failed');
                }

                const data = await response.json();
                this.setDeleteJob(filename, {
                    jobId: data.job_id,
                    status: 'running',
                    message: data.message || `正在删除 ${filename}`,
                    collapsed: false
                });
                this.startDeleteJobPolling(filename, data.job_id);

            } catch (error) {
                this.setDeleteJob(filename, {
                    status: 'failed',
                    message: '删除文档失败：' + error.message,
                    collapsed: false,
                    steps: this.deleteJobs[filename]?.steps || this.createDeleteSteps()
                });
            }
        },

        getFileIcon(fileType) {
            if (fileType === 'PDF') {
                return 'fas fa-file-pdf';
            } else if (fileType === 'Word') {
                return 'fas fa-file-word';
            } else if (fileType === 'Excel') {
                return 'fas fa-file-excel';
            }
            return 'fas fa-file';
        }
    },
    watch: {
        messages: {
            handler() {
                this.$nextTick(() => {
                    this.scrollToBottom();
                });
            },
            deep: true
        }
    }
}).mount('#app');
