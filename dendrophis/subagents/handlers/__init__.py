"""Subagent handlers — actual implementations."""

from __future__ import annotations

from .code_reviewer import CodeReviewerHandler
from .code_reviewer import execute as code_reviewer_execute
from .code_writer import CodeWriterHandler
from .debugger import DebuggerHandler
from .debugger import execute as debugger_execute
from .planner import PlannerHandler
from .planner import execute as planner_execute
from .researcher import ResearcherHandler
from .scout import ScoutHandler
from .scout import execute as scout_execute
from .system_admin import SystemAdminHandler
from .system_admin import execute as system_admin_execute
from .test_runner import TestRunnerHandler

__all__ = [
    "CodeReviewerHandler",
    "CodeWriterHandler",
    "DebuggerHandler",
    "PlannerHandler",
    "ResearcherHandler",
    "ScoutHandler",
    "SystemAdminHandler",
    "TestRunnerHandler",
    "code_reviewer_execute",
    "debugger_execute",
    "planner_execute",
    "scout_execute",
    "system_admin_execute",
]
