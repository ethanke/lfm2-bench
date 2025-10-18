"""
SWE-Bench-Lite agent interface for LFM2 model
Handles task execution, tool calling, and detailed metric collection
"""

import logging
import json
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict, field
from enum import Enum
import time
from datetime import datetime

from .model_loader import LFM2ModelLoader, InferenceMetrics
from .config import ModelConfig

logger = logging.getLogger(__name__)

class TaskStatus(Enum):
    """Status of a task execution"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"

@dataclass
class ToolCall:
    """Represents a tool call made by the agent"""
    name: str
    args: Dict[str, Any]
    timestamp: float
    result: Optional[Any] = None
    error: Optional[str] = None
    execution_time: float = 0.0

@dataclass
class TaskExecution:
    """Complete execution record for a single task"""
    task_id: str
    task_name: str
    difficulty: str
    category: str
    
    status: TaskStatus = TaskStatus.PENDING
    
    # Input/Output
    prompt: str = ""
    response: str = ""
    
    # Metrics
    inference_metrics: Optional[InferenceMetrics] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    
    # Performance
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    total_time: float = 0.0
    
    # Evaluation
    success: bool = False
    completion_percentage: float = 0.0
    error_message: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "difficulty": self.difficulty,
            "category": self.category,
            "status": self.status.value,
            "prompt": self.prompt,
            "response": self.response[:500],  # First 500 chars
            "inference_metrics": asdict(self.inference_metrics) if self.inference_metrics else None,
            "tool_calls": [asdict(tc) for tc in self.tool_calls],
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_time": self.total_time,
            "success": self.success,
            "completion_percentage": self.completion_percentage,
            "error_message": self.error_message,
        }

class SWEBenchAgent:
    """Agent for executing SWE-Bench tasks using LFM2"""
    
    def __init__(self, model_loader: LFM2ModelLoader):
        self.model_loader = model_loader
        self.executions: List[TaskExecution] = []
        self.current_execution: Optional[TaskExecution] = None
        
        # System prompt for agentic coding
        self.system_prompt = """You are an expert software engineer assistant. Your task is to analyze code, 
identify issues, and implement fixes or features. You have access to tools to read files, 
run tests, and execute code. Use the following tools when needed:

Available tools:
- [TOOL: read_file(path)] - Read a file
- [TOOL: write_file(path, content)] - Write to a file
- [TOOL: run_test(path)] - Run a test file
- [TOOL: execute_code(code)] - Execute Python code
- [TOOL: search_files(pattern)] - Search for files

Be systematic:
1. First understand the problem
2. Read relevant files
3. Analyze the issue
4. Implement a solution
5. Test your changes

Format your tool calls as: [TOOL: name(args)]
"""
    
    def execute_task(
        self,
        task_id: str,
        task_name: str,
        task_description: str,
        difficulty: str = "medium",
        category: str = "bug_fix",
        timeout: int = 300,
    ) -> TaskExecution:
        """
        Execute a single SWE-Bench task
        
        Args:
            task_id: Unique task identifier
            task_name: Human-readable task name
            task_description: Description of the task
            difficulty: Task difficulty level
            category: Task category
            timeout: Timeout in seconds
            
        Returns:
            TaskExecution with detailed results
        """
        execution = TaskExecution(
            task_id=task_id,
            task_name=task_name,
            difficulty=difficulty,
            category=category,
            prompt=task_description,
        )
        
        self.current_execution = execution
        execution.start_time = time.time()
        execution.status = TaskStatus.IN_PROGRESS
        
        try:
            # Build the prompt
            full_prompt = f"{self.system_prompt}\n\nTask: {task_name}\n\nDescription:\n{task_description}"
            
            # Generate response
            logger.info(f"Executing task {task_id}: {task_name}")
            
            response_text, metrics = self.model_loader.generate(
                prompt=full_prompt,
                max_tokens=8192,
                temperature=0.7,
                track_tools=True,
            )
            
            execution.response = response_text
            execution.inference_metrics = metrics
            
            # Extract tool calls
            tool_calls = self.model_loader.extract_tool_calls(response_text)
            for tool_call_dict in tool_calls:
                tool_call = ToolCall(
                    name=tool_call_dict.get("name", "unknown"),
                    args={"raw": tool_call_dict.get("args", "")},
                    timestamp=time.time(),
                )
                execution.tool_calls.append(tool_call)
            
            # Simple heuristic: check if response contains solution markers
            if any(marker in response_text.lower() for marker in ["implemented", "fixed", "solution", "done"]):
                execution.success = True
                execution.completion_percentage = 0.95
            else:
                execution.completion_percentage = 0.5
            
            execution.status = TaskStatus.COMPLETED
            
        except Exception as e:
            logger.error(f"Task {task_id} failed: {e}")
            execution.error_message = str(e)
            execution.status = TaskStatus.FAILED
            execution.success = False
        
        finally:
            execution.end_time = time.time()
            execution.total_time = execution.end_time - execution.start_time
            self.executions.append(execution)
            self.current_execution = None
        
        return execution
    
    def get_execution_summary(self) -> Dict[str, Any]:
        """Get summary of all task executions"""
        if not self.executions:
            return {"message": "No executions recorded yet"}
        
        total_tasks = len(self.executions)
        completed_tasks = sum(1 for e in self.executions if e.status == TaskStatus.COMPLETED)
        successful_tasks = sum(1 for e in self.executions if e.success)
        failed_tasks = sum(1 for e in self.executions if e.status == TaskStatus.FAILED)
        
        total_time = sum(e.total_time for e in self.executions)
        avg_time = total_time / total_tasks if total_tasks > 0 else 0
        
        total_tool_calls = sum(len(e.tool_calls) for e in self.executions)
        avg_tool_calls = total_tool_calls / total_tasks if total_tasks > 0 else 0
        
        return {
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "successful_tasks": successful_tasks,
            "failed_tasks": failed_tasks,
            "success_rate": (successful_tasks / total_tasks * 100) if total_tasks > 0 else 0,
            "total_execution_time": total_time,
            "average_execution_time": avg_time,
            "total_tool_calls": total_tool_calls,
            "average_tool_calls_per_task": avg_tool_calls,
            "by_difficulty": self._summarize_by_difficulty(),
            "by_category": self._summarize_by_category(),
        }
    
    def _summarize_by_difficulty(self) -> Dict[str, Dict[str, Any]]:
        """Summarize results by difficulty level"""
        by_difficulty = {}
        
        for execution in self.executions:
            diff = execution.difficulty
            if diff not in by_difficulty:
                by_difficulty[diff] = {
                    "total": 0,
                    "successful": 0,
                    "failed": 0,
                    "avg_time": 0,
                    "total_time": 0,
                }
            
            by_difficulty[diff]["total"] += 1
            if execution.success:
                by_difficulty[diff]["successful"] += 1
            else:
                by_difficulty[diff]["failed"] += 1
            by_difficulty[diff]["total_time"] += execution.total_time
        
        # Calculate averages
        for diff in by_difficulty:
            total = by_difficulty[diff]["total"]
            if total > 0:
                by_difficulty[diff]["avg_time"] = by_difficulty[diff]["total_time"] / total
                by_difficulty[diff]["success_rate"] = (
                    by_difficulty[diff]["successful"] / total * 100
                )
        
        return by_difficulty
    
    def _summarize_by_category(self) -> Dict[str, Dict[str, Any]]:
        """Summarize results by task category"""
        by_category = {}
        
        for execution in self.executions:
            cat = execution.category
            if cat not in by_category:
                by_category[cat] = {
                    "total": 0,
                    "successful": 0,
                    "failed": 0,
                    "avg_time": 0,
                    "total_time": 0,
                }
            
            by_category[cat]["total"] += 1
            if execution.success:
                by_category[cat]["successful"] += 1
            else:
                by_category[cat]["failed"] += 1
            by_category[cat]["total_time"] += execution.total_time
        
        # Calculate averages
        for cat in by_category:
            total = by_category[cat]["total"]
            if total > 0:
                by_category[cat]["avg_time"] = by_category[cat]["total_time"] / total
                by_category[cat]["success_rate"] = (
                    by_category[cat]["successful"] / total * 100
                )
        
        return by_category
    
    def save_executions(self, filepath: str):
        """Save all execution records to JSON file"""
        executions_data = [e.to_dict() for e in self.executions]
        with open(filepath, "w") as f:
            json.dump(executions_data, f, indent=2, default=str)
        logger.info(f"Executions saved to {filepath}")
    
    def save_summary(self, filepath: str):
        """Save summary statistics to JSON file"""
        summary = self.get_execution_summary()
        with open(filepath, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        logger.info(f"Summary saved to {filepath}")
