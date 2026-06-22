"""
多 Agent 协作模块
==================

本模块实现了基于智能调度器的多 Agent 协作架构。

核心组件：
1. SmartRouterAgent: 智能调度器，负责任务分类和路由（router_agent_v2.py）

架构说明：
- 路由层：SmartRouterAgent 负责任务分类、路由、回退
- 接口层：BaseExpertAgent 定义统一Agent接口（backend/agent/base_agent_interface.py）
- 实现层：各专家Agent通过适配器模式实现（backend/agent/adapters/ 和 backend/agent/experts/）
"""

from .router_agent_v2 import (
    SmartRouterAgent,
    TaskClassifier,
    TaskClassification,
)

__all__ = [
    "SmartRouterAgent",
    "TaskClassifier",
    "TaskClassification",
]
