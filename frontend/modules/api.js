/**
 * API 工具 - 统一封装后端 API 调用
 * 方案C的"简易Pinia"，管理所有后端请求
 */

const API_BASE = '';

export const api = {
    // ===== 通用请求 =====
    async request(endpoint, options = {}) {
        const url = `${API_BASE}${endpoint}`;
        const token = localStorage.getItem('token');
        
        const headers = {
            'Content-Type': 'application/json',
            ...(token ? { 'Authorization': `Bearer ${token}` } : {}),
            ...options.headers,
        };

        try {
            const response = await fetch(url, { ...options, headers });
            if (!response.ok) {
                const error = await response.json().catch(() => ({ detail: response.statusText }));
                throw new Error(error.detail || `HTTP ${response.status}`);
            }
            return await response.json();
        } catch (err) {
            console.error(`API Error [${endpoint}]:`, err.message);
            throw err;
        }
    },

    // ===== Agent 相关 =====
    async getAgents() {
        return this.request('/api/agents');
    },

    async getAgent(name) {
        return this.request(`/api/agents/${name}`);
    },

    // ===== 聊天相关 =====
    async sendChat(message, options = {}) {
        return this.request('/api/chat', {
            method: 'POST',
            body: JSON.stringify({ message, ...options }),
        });
    },

    async* streamChat(message, options = {}) {
        const token = localStorage.getItem('token');
        const response = await fetch('/api/chat/stream', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                ...(token ? { 'Authorization': `Bearer ${token}` } : {}),
            },
            body: JSON.stringify({ message, stream: true, ...options }),
        });

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n\n');
            buffer = lines.pop();

            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    const data = line.slice(6);
                    if (data === '[DONE]') return;
                    try {
                        yield JSON.parse(data);
                    } catch (e) {
                        console.warn('Failed to parse SSE data:', data);
                    }
                }
            }
        }
    },

    // ===== 任务状态 =====
    async getTask(taskId, includeHistory = false) {
        const params = new URLSearchParams();
        if (includeHistory) params.set('include_history', 'true');
        return this.request(`/api/tasks/${taskId}${params.toString() ? '?' + params.toString() : ''}`);
    },

    async resumeTask(taskId) {
        return this.request(`/api/tasks/${taskId}/resume`, { method: 'POST' });
    },

    // ===== 记忆相关 =====
    async getUserMemory(userId, memoryType = '') {
        const params = new URLSearchParams();
        if (memoryType) params.set('memory_type', memoryType);
        return this.request(`/api/memory/${userId}${params.toString() ? '?' + params.toString() : ''}`);
    },

    async clearUserMemory(userId) {
        return this.request(`/api/memory/${userId}`, { method: 'DELETE' });
    },

    // ===== Token 预算 =====
    async getTokenStatus(userId) {
        return this.request(`/api/tokens/${userId}`);
    },
};

export const apiStore = {
    agents: [],
    currentAgent: null,
    loading: false,
    error: null,

    async loadAgents() {
        this.loading = true;
        this.error = null;
        try {
            const data = await api.getAgents();
            this.agents = data.agents || [];
            return this.agents;
        } catch (err) {
            this.error = err.message;
            return [];
        } finally {
            this.loading = false;
        }
    },
};
