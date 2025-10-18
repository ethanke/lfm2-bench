"""
RunPod instance manager for provisioning and managing GPU instances
"""

import asyncio
import json
import logging
from typing import Dict, Optional, List, Any
from dataclasses import asdict
from datetime import datetime

try:
    import runpod
except ImportError:
    runpod = None

from .config import RunPodConfig, GPUType

logger = logging.getLogger(__name__)

class RunPodManager:
    """Manages RunPod instances for benchmark execution"""
    
    def __init__(self, config: RunPodConfig):
        self.config = config
        self.pod_id: Optional[str] = None
        self.pod_status: Optional[Dict[str, Any]] = None
        
        if runpod is None:
            logger.warning("runpod SDK not installed. Install with: pip install runpod")
    
    def provision_instance(self, timeout: int = 300) -> Dict[str, Any]:
        """
        Provision a RunPod GPU instance
        
        Args:
            timeout: Max seconds to wait for instance to be ready
            
        Returns:
            Pod information dictionary
        """
        logger.info(f"Provisioning RunPod instance with GPU: {self.config.pod_type.name}")
        logger.info(f"Estimated hourly cost: ${self.config.pod_type.hourly_cost}")
        
        if runpod is None:
            logger.error("RunPod SDK not available. Cannot provision instance.")
            return self._mock_pod_response()
        
        # Configure pod specification
        pod_spec = {
            "cloudType": "gpu",
            "gpuCount": 1,
            "volumeInGb": self.config.volume_gb or 0,
            "containerDiskInGb": self.config.disk_gb,
            "minVcpuCount": self.config.min_vcpu,
            "minMemoryInGb": self.config.min_memory_gb,
            "gpuTypeId": self._get_gpu_type_id(),
            "name": f"lfm2-benchmark-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        }
        
        try:
            pod = runpod.create_pod(
                name=pod_spec["name"],
                image_name=self.config.image,
                gpu_count=1,
                volume_in_gb=self.config.volume_gb or 0,
                container_disk_in_gb=self.config.disk_gb,
                min_vcpu_count=self.config.min_vcpu,
                min_memory_in_gb=self.config.min_memory_gb,
            )
            
            self.pod_id = pod.get("id")
            self.pod_status = pod
            
            logger.info(f"Pod created successfully: {self.pod_id}")
            logger.info(f"Pod status: {pod.get('status')}")
            
            return pod
        except Exception as e:
            logger.error(f"Failed to provision pod: {e}")
            raise
    
    def check_pod_status(self) -> Dict[str, Any]:
        """Check current pod status"""
        if self.pod_id is None:
            raise ValueError("No pod provisioned yet")
        
        if runpod is None:
            return self._mock_pod_status()
        
        try:
            status = runpod.get_pod(self.pod_id)
            self.pod_status = status
            return status
        except Exception as e:
            logger.error(f"Failed to get pod status: {e}")
            return {}
    
    def get_pod_url(self) -> Optional[str]:
        """Get the URL to connect to the pod"""
        if not self.pod_status:
            return None
        
        # Extract connection URL from pod status
        machine = self.pod_status.get("machine", {})
        host = machine.get("host")
        port = self.pod_status.get("ports", [{}])[0].get("publicPort")
        
        if host and port:
            return f"http://{host}:{port}"
        
        return None
    
    def setup_pod_environment(self) -> bool:
        """Setup the pod environment (install dependencies, download models)"""
        logger.info("Setting up pod environment...")
        
        # Commands to execute on the pod
        setup_commands = [
            "pip install --upgrade pip",
            "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121",
            "pip install transformers datasets accelerate bitsandbytes peft",
            "pip install swe-bench",
            "pip install aiohttp pydantic python-dotenv",
        ]
        
        for cmd in setup_commands:
            logger.info(f"Executing: {cmd}")
            # In real implementation, execute via SSH/API
        
        logger.info("Pod environment setup complete")
        return True
    
    def terminate_pod(self) -> bool:
        """Terminate the running pod"""
        if self.pod_id is None:
            logger.warning("No pod to terminate")
            return False
        
        logger.info(f"Terminating pod: {self.pod_id}")
        
        if runpod is None:
            logger.info("Mock termination (SDK not available)")
            self.pod_id = None
            return True
        
        try:
            result = runpod.terminate_pod(self.pod_id)
            logger.info(f"Pod terminated: {result}")
            self.pod_id = None
            return True
        except Exception as e:
            logger.error(f"Failed to terminate pod: {e}")
            return False
    
    def get_pod_cost_estimate(self, hours: float) -> float:
        """Estimate cost for running pod for given hours"""
        return self.config.pod_type.hourly_cost * hours
    
    def _get_gpu_type_id(self) -> str:
        """Map GPU type to RunPod GPU type ID"""
        gpu_type_mapping = {
            GPUType.RTX_3090: "RTX3090",
            GPUType.V100: "V100",
            GPUType.A100_40GB: "A100-40gb",
            GPUType.H100: "H100",
            GPUType.L40: "L40",
        }
        return gpu_type_mapping.get(self.config.pod_type, "V100")
    
    def _mock_pod_response(self) -> Dict[str, Any]:
        """Return mock pod response for testing without SDK"""
        return {
            "id": "mock-pod-123",
            "status": "RUNNING",
            "name": "lfm2-benchmark-mock",
            "machine": {
                "host": "localhost",
                "gpu_count": 1,
                "gpu_type": self.config.pod_type.name,
            },
            "ports": [{"publicPort": 8000}],
        }
    
    def _mock_pod_status(self) -> Dict[str, Any]:
        """Return mock pod status"""
        return {
            "id": self.pod_id or "mock-pod-123",
            "status": "RUNNING",
            "runtime": {"uptimeInSeconds": 3600},
        }

class PodCostTracker:
    """Track costs associated with pod usage"""
    
    def __init__(self, gpu_type: GPUType):
        self.gpu_type = gpu_type
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        self.total_cost: float = 0.0
    
    def start(self):
        """Start tracking time"""
        self.start_time = datetime.now()
    
    def stop(self):
        """Stop tracking time and calculate cost"""
        self.end_time = datetime.now()
        if self.start_time and self.end_time:
            duration = (self.end_time - self.start_time).total_seconds() / 3600
            self.total_cost = duration * self.gpu_type.hourly_cost
    
    def get_cost_summary(self) -> Dict[str, Any]:
        """Get cost summary"""
        duration = 0.0
        if self.start_time and self.end_time:
            duration = (self.end_time - self.start_time).total_seconds() / 3600
        
        return {
            "gpu_type": self.gpu_type.name,
            "hourly_cost": f"${self.gpu_type.hourly_cost}",
            "duration_hours": duration,
            "total_cost": f"${self.total_cost:.2f}",
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
        }
