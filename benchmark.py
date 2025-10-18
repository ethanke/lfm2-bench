"""
Main benchmark orchestrator for LFM2 on SWE-Bench-Lite
Coordinates RunPod provisioning, model loading, and task execution
"""

import logging
import os
import sys
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio

from .config import BenchmarkConfig, get_default_config, ModelConfig, RunPodConfig, SWEBenchConfig, MetricsConfig, GPUType, get_best_gpu_for_budget
from .runpod_manager import RunPodManager, PodCostTracker
from .model_loader import LFM2ModelLoader
from .swe_bench_agent import SWEBenchAgent, TaskExecution

logger = logging.getLogger(__name__)

class LFM2Benchmark:
    """Main benchmark orchestrator"""
    
    def __init__(self, config: Optional[BenchmarkConfig] = None):
        self.config = config or get_default_config()
        self._setup_logging()
        self._setup_directories()
        
        self.runpod_manager: Optional[RunPodManager] = None
        self.model_loader: Optional[LFM2ModelLoader] = None
        self.agent: Optional[SWEBenchAgent] = None
        self.cost_tracker: Optional[PodCostTracker] = None
        
        logger.info("LFM2 Benchmark initialized")
        logger.info(f"Config: Model={self.config.model.model_name}, GPU={self.config.runpod.pod_type.name}")
    
    def _setup_logging(self):
        """Setup logging configuration"""
        log_file = Path(self.config.metrics.logs_dir) / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        logging.basicConfig(
            level=logging.DEBUG if self.config.verbose else logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout),
            ]
        )
        
        logger.info(f"Logging to {log_file}")
    
    def _setup_directories(self):
        """Create output directories"""
        for dir_path in [
            self.config.metrics.output_dir,
            self.config.metrics.logs_dir,
            self.config.metrics.metrics_dir,
            self.config.metrics.trajectories_dir,
        ]:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Output directories created at {self.config.metrics.output_dir}")
    
    def setup_infrastructure(self) -> bool:
        """
        Setup RunPod and model infrastructure
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info("=" * 80)
            logger.info("SETTING UP INFRASTRUCTURE")
            logger.info("=" * 80)
            
            # Setup RunPod
            logger.info("\n[1/3] Provisioning RunPod instance...")
            self.runpod_manager = RunPodManager(self.config.runpod)
            self.cost_tracker = PodCostTracker(self.config.runpod.pod_type)
            
            if not self.config.dry_run:
                pod_info = self.runpod_manager.provision_instance()
                logger.info(f"Pod provisioned: {pod_info}")
                
                # Setup pod environment
                self.runpod_manager.setup_pod_environment()
                self.cost_tracker.start()
            else:
                logger.info("DRY RUN: Skipping RunPod provisioning")
            
            # Load model
            logger.info("\n[2/3] Loading LFM2 model...")
            self.model_loader = LFM2ModelLoader(self.config.model)
            
            if self.model_loader.load_model():
                logger.info("Model loaded successfully")
            else:
                logger.error("Failed to load model")
                return False
            
            # Initialize agent
            logger.info("\n[3/3] Initializing SWE-Bench agent...")
            self.agent = SWEBenchAgent(self.model_loader)
            logger.info("Agent initialized")
            
            logger.info("\nInfrastructure setup complete!")
            return True
        
        except Exception as e:
            logger.error(f"Infrastructure setup failed: {e}")
            return False
    
    def load_benchmark_tasks(self) -> List[Dict[str, Any]]:
        """
        Load SWE-Bench-Lite tasks
        
        Returns:
            List of task dictionaries
        """
        logger.info("Loading SWE-Bench-Lite tasks...")
        
        # Mock tasks for demonstration
        # In production, this would load from swe-bench repository
        tasks = self._generate_mock_tasks()
        
        logger.info(f"Loaded {len(tasks)} tasks")
        return tasks
    
    def _generate_mock_tasks(self) -> List[Dict[str, Any]]:
        """Generate mock SWE-Bench tasks for demonstration"""
        mock_tasks = [
            {
                "task_id": "swe_001",
                "name": "Bug Fix: Off-by-one error in pagination",
                "description": """
Fix an off-by-one error in the pagination system. The current implementation shows:
- Items 1-10 on page 1
- Items 11-20 on page 2
But it should show:
- Items 1-10 on page 1
- Items 11-19 on page 2
- Item 20 on page 3

Analyze the code and fix the issue.
                """,
                "difficulty": "easy",
                "category": "bug_fix",
            },
            {
                "task_id": "swe_002",
                "name": "Feature: Add caching to API responses",
                "description": """
Implement caching for API responses. Requirements:
1. Cache GET requests for 5 minutes
2. Invalidate cache on POST/PUT/DELETE
3. Use Redis as cache backend
4. Log cache hits/misses

Implement this feature with proper testing.
                """,
                "difficulty": "medium",
                "category": "feature_impl",
            },
            {
                "task_id": "swe_003",
                "name": "Refactor: Extract configuration to environment variables",
                "description": """
Refactor the application to use environment variables for configuration:
1. Database URL
2. API keys
3. Debug mode
4. Log level

Support .env file loading with python-dotenv.
                """,
                "difficulty": "easy",
                "category": "refactor",
            },
        ]
        
        return mock_tasks
    
    def run_benchmark(self, num_tasks: Optional[int] = None) -> Dict[str, Any]:
        """
        Run the full benchmark
        
        Args:
            num_tasks: Number of tasks to run (None for all)
            
        Returns:
            Benchmark results
        """
        try:
            logger.info("\n" + "=" * 80)
            logger.info("STARTING BENCHMARK")
            logger.info("=" * 80)
            
            if self.agent is None:
                logger.error("Agent not initialized. Call setup_infrastructure() first.")
                return {}
            
            # Load tasks
            tasks = self.load_benchmark_tasks()
            
            # Limit tasks if specified
            if num_tasks:
                tasks = tasks[:num_tasks]
            
            logger.info(f"\nRunning {len(tasks)} tasks...\n")
            
            # Execute tasks
            for i, task in enumerate(tasks, 1):
                logger.info(f"\nTask {i}/{len(tasks)}: {task['name']}")
                logger.info("-" * 80)
                
                execution = self.agent.execute_task(
                    task_id=task["task_id"],
                    task_name=task["name"],
                    task_description=task["description"],
                    difficulty=task["difficulty"],
                    category=task["category"],
                    timeout=self.config.swe_bench.timeout_per_task,
                )
                
                # Log execution details
                self._log_execution(execution, i, len(tasks))
            
            # Generate report
            logger.info("\n" + "=" * 80)
            logger.info("BENCHMARK COMPLETE")
            logger.info("=" * 80)
            
            results = self._generate_report()
            return results
        
        except Exception as e:
            logger.error(f"Benchmark execution failed: {e}")
            raise
    
    def _log_execution(self, execution: TaskExecution, task_num: int, total_tasks: int):
        """Log details of a task execution"""
        logger.info(f"\nExecution Results:")
        logger.info(f"  Status: {execution.status.value}")
        logger.info(f"  Success: {execution.success}")
        logger.info(f"  Completion: {execution.completion_percentage * 100:.1f}%")
        logger.info(f"  Time: {execution.total_time:.2f}s")
        
        if execution.inference_metrics:
            m = execution.inference_metrics
            logger.info(f"  Model Metrics:")
            logger.info(f"    - Tokens generated: {m.generated_tokens}")
            logger.info(f"    - Latency: {m.latency_seconds:.2f}s")
            logger.info(f"    - Throughput: {m.tokens_per_second:.1f} tokens/s")
            logger.info(f"    - Memory: {m.memory_allocated_mb:.1f} MB")
        
        if execution.tool_calls:
            logger.info(f"  Tool calls: {len(execution.tool_calls)}")
            for tool_call in execution.tool_calls:
                logger.info(f"    - {tool_call.name}: {tool_call.args}")
        
        if execution.error_message:
            logger.error(f"  Error: {execution.error_message}")
    
    def _generate_report(self) -> Dict[str, Any]:
        """Generate comprehensive benchmark report"""
        report = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "model": self.config.model.model_name,
                "gpu": self.config.runpod.pod_type.name,
                "num_tasks": len(self.agent.executions) if self.agent else 0,
            },
            "agent_summary": self.agent.get_execution_summary() if self.agent else {},
            "model_summary": self.model_loader.get_metrics_summary() if self.model_loader else {},
        }
        
        # Add cost information
        if self.cost_tracker:
            self.cost_tracker.stop()
            report["cost"] = self.cost_tracker.get_cost_summary()
        
        return report
    
    def save_results(self):
        """Save all results to files"""
        logger.info("\nSaving results...")
        
        if self.agent:
            # Save task executions
            executions_file = Path(self.config.metrics.trajectories_dir) / "executions.json"
            self.agent.save_executions(str(executions_file))
            
            # Save summary
            summary_file = Path(self.config.metrics.metrics_dir) / "summary.json"
            self.agent.save_summary(str(summary_file))
        
        if self.model_loader:
            # Save model metrics
            model_metrics_file = Path(self.config.metrics.metrics_dir) / "model_metrics.json"
            self.model_loader.save_metrics(str(model_metrics_file))
        
        logger.info(f"Results saved to {self.config.metrics.output_dir}")
    
    def cleanup(self):
        """Cleanup resources"""
        logger.info("\n" + "=" * 80)
        logger.info("CLEANUP")
        logger.info("=" * 80)
        
        if self.runpod_manager:
            logger.info("Terminating RunPod instance...")
            self.runpod_manager.terminate_pod()
        
        logger.info("Cleanup complete")
    
    def run_full_benchmark(self, num_tasks: Optional[int] = None) -> Dict[str, Any]:
        """
        Run complete benchmark pipeline
        
        Args:
            num_tasks: Number of tasks to run
            
        Returns:
            Complete benchmark results
        """
        try:
            # Setup
            if not self.setup_infrastructure():
                return {"error": "Infrastructure setup failed"}
            
            # Run benchmark
            results = self.run_benchmark(num_tasks)
            
            # Save results
            self.save_results()
            
            return results
        
        finally:
            # Always cleanup
            self.cleanup()

def main():
    """Main entry point for benchmark"""
    import argparse
    
    parser = argparse.ArgumentParser(description="LFM2 Benchmark on SWE-Bench-Lite")
    parser.add_argument("--num-tasks", type=int, default=None, help="Number of tasks to run")
    parser.add_argument("--model", type=str, default="LiquidAI/LFM2-70B", help="Model name")
    parser.add_argument("--gpu", type=str, default="V100", help="GPU type")
    parser.add_argument("--dry-run", action="store_true", help="Dry run without RunPod")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    parser.add_argument("--output-dir", type=str, default="./benchmark_results", help="Output directory")
    
    args = parser.parse_args()
    
    # Create config
    config = get_default_config()
    config.model.model_name = args.model
    config.runpod.pod_type = GPUType[args.gpu]
    config.dry_run = args.dry_run
    config.verbose = args.verbose
    config.metrics.output_dir = args.output_dir
    
    # Run benchmark
    benchmark = LFM2Benchmark(config)
    results = benchmark.run_full_benchmark(args.num_tasks)
    
    logger.info("\n" + "=" * 80)
    logger.info("FINAL RESULTS")
    logger.info("=" * 80)
    logger.info(json.dumps(results, indent=2, default=str))

if __name__ == "__main__":
    main()
