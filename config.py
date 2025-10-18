"""
Configuration for LFM2 benchmarking on SWE-Bench-Lite
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum

class GPUType(Enum):
    """Available GPU options on RunPod with price-performance ratio"""
    # Format: (price_per_hour, performance_score, tflops)
    RTX_3090 = ("0.85", 90, 28500)      # Best budget option
    V100 = ("1.30", 85, 14100)          # Good balance
    A100_40GB = ("2.50", 100, 19500)    # Best for large models
    H100 = ("3.50", 110, 40000)         # Premium performance
    L40 = ("1.50", 88, 22500)           # Good alternative

    @property
    def hourly_cost(self) -> float:
        return float(self.value[0])
    
    @property
    def perf_score(self) -> int:
        return self.value[1]
    
    @property
    def tflops(self) -> int:
        return self.value[2]
    
    @property
    def price_performance_ratio(self) -> float:
        """Lower is better (cheaper per unit of performance)"""
        return self.hourly_cost / self.perf_score

@dataclass
class ModelConfig:
    """LFM2 model configuration"""
    model_name: str = "LiquidAI/LFM2-70B"
    model_id: str = "liquid-ai-lfm2-70b"
    precision: str = "float16"  # float16, bfloat16, float32
    max_tokens: int = 8192
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    repetition_penalty: float = 1.0
    
    # Agentic coding specific
    enable_function_calling: bool = True
    enable_tool_use: bool = True
    enable_code_execution: bool = False  # Safety first

@dataclass
class RunPodConfig:
    """RunPod configuration for instance management"""
    api_key: Optional[str] = None  # Set via environment
    pod_type: GPUType = GPUType.V100  # Best price-performance ratio
    min_vcpu: int = 4
    min_memory_gb: int = 32
    disk_gb: int = 100
    volume_gb: Optional[int] = 50
    image: str = "nvidia/cuda:12.1.1-devel-ubuntu22.04"
    
    # Auto-scaling
    auto_scale: bool = True
    max_pods: int = 1  # For this benchmark, keep it single

@dataclass
class SWEBenchConfig:
    """SWE-Bench-Lite configuration"""
    benchmark_lite: bool = True
    num_tasks: int = 300  # Full lite set
    tasks_subset: Optional[List[str]] = None  # Specific tasks to run
    timeout_per_task: int = 300  # seconds
    max_retries: int = 2
    
    # Task filtering
    difficulty_levels: List[str] = field(default_factory=lambda: ["easy", "medium", "hard"])
    categories: List[str] = field(default_factory=lambda: ["bug_fix", "feature_impl", "refactor"])

@dataclass
class MetricsConfig:
    """Metrics collection configuration"""
    collect_detailed_logs: bool = True
    track_tool_calls: bool = True
    track_api_calls: bool = True
    track_memory_usage: bool = True
    track_latency: bool = True
    save_trajectories: bool = True
    
    # Output paths
    output_dir: str = "./benchmark_results"
    logs_dir: str = "./benchmark_results/logs"
    metrics_dir: str = "./benchmark_results/metrics"
    trajectories_dir: str = "./benchmark_results/trajectories"

@dataclass
class BenchmarkConfig:
    """Root configuration combining all settings"""
    model: ModelConfig = field(default_factory=ModelConfig)
    runpod: RunPodConfig = field(default_factory=RunPodConfig)
    swe_bench: SWEBenchConfig = field(default_factory=SWEBenchConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    
    # General settings
    verbose: bool = True
    dry_run: bool = False
    parallel_tasks: int = 1

def get_default_config() -> BenchmarkConfig:
    """Get default benchmark configuration"""
    return BenchmarkConfig()

def get_best_gpu_for_budget(max_hourly_cost: float = 2.0) -> GPUType:
    """
    Get the best GPU within budget constraint
    Returns GPU with best price-performance ratio within budget
    """
    valid_gpus = [gpu for gpu in GPUType if gpu.hourly_cost <= max_hourly_cost]
    if not valid_gpus:
        raise ValueError(f"No GPU available within budget: ${max_hourly_cost}/hour")
    
    return min(valid_gpus, key=lambda g: g.price_performance_ratio)
