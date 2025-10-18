"""
LFM2 model loader and inference wrapper
Handles model loading, optimization, and inference with detailed tracking
"""

import logging
import time
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

from .config import ModelConfig

logger = logging.getLogger(__name__)

@dataclass
class InferenceMetrics:
    """Metrics for a single inference call"""
    prompt_length: int
    generated_tokens: int
    total_tokens: int
    latency_seconds: float
    tokens_per_second: float
    memory_peak_mb: float
    memory_allocated_mb: float
    model_name: str
    timestamp: str

class LFM2ModelLoader:
    """Load and manage LFM2 model for inference"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = self._get_device()
        self.metrics_history: List[InferenceMetrics] = []
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"Model config: {config.model_name}")
    
    def load_model(self) -> bool:
        """
        Load the LFM2 model
        
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Loading tokenizer from {self.config.model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            
            logger.info(f"Loading model {self.config.model_name}...")
            
            # Determine torch dtype
            dtype = self._get_torch_dtype()
            
            # Load model with optimizations
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=dtype,
                device_map="auto" if self.device.type == "cuda" else None,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            
            # Adjust max_tokens if model has smaller max length
            if hasattr(self.model.config, 'max_position_embeddings'):
                model_max_length = self.model.config.max_position_embeddings
                if self.config.max_tokens > model_max_length:
                    logger.warning(f"Reducing max_tokens from {self.config.max_tokens} to {model_max_length} (model limit)")
                    self.config.max_tokens = model_max_length // 2  # Leave room for prompt
            
            # Set model to eval mode
            self.model.eval()
            
            logger.info("Model loaded successfully")
            return True
        
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        track_tools: bool = True,
    ) -> Tuple[str, InferenceMetrics]:
        """
        Generate text using the model
        
        Args:
            prompt: Input prompt
            max_tokens: Max tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            track_tools: Whether to track tool calls in response
            
        Returns:
            Tuple of (generated_text, metrics)
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Use config defaults if not specified
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature if temperature is not None else self.config.temperature
        top_p = top_p or self.config.top_p
        top_k = top_k or self.config.top_k
        
        # Record metrics
        start_time = time.time()
        initial_memory = torch.cuda.memory_allocated() if self.device.type == "cuda" else 0
        
        try:
            # Tokenize input
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            prompt_length = inputs["input_ids"].shape[1]
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=self.config.repetition_penalty,
                    do_sample=temperature > 0,
                    pad_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            
            # Decode
            generated_text = self.tokenizer.decode(
                outputs.sequences[0][prompt_length:],
                skip_special_tokens=True
            )
            
            # Calculate metrics
            end_time = time.time()
            latency = end_time - start_time
            generated_tokens = outputs.sequences.shape[1] - prompt_length
            total_tokens = prompt_length + generated_tokens
            tokens_per_second = generated_tokens / latency if latency > 0 else 0
            
            # Memory metrics
            peak_memory = torch.cuda.max_memory_allocated() if self.device.type == "cuda" else 0
            current_memory = torch.cuda.memory_allocated() if self.device.type == "cuda" else 0
            
            metrics = InferenceMetrics(
                prompt_length=prompt_length,
                generated_tokens=generated_tokens,
                total_tokens=total_tokens,
                latency_seconds=latency,
                tokens_per_second=tokens_per_second,
                memory_peak_mb=peak_memory / 1024 / 1024,
                memory_allocated_mb=current_memory / 1024 / 1024,
                model_name=self.config.model_name,
                timestamp=datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S"),
            )
            
            self.metrics_history.append(metrics)
            
            logger.info(
                f"Generated {generated_tokens} tokens in {latency:.2f}s "
                f"({tokens_per_second:.1f} tokens/s)"
            )
            
            return generated_text, metrics
        
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
    
    def extract_tool_calls(self, response_text: str) -> List[Dict[str, Any]]:
        """
        Extract tool calls from model response
        Looks for patterns like <tool>name</tool> or similar markers
        
        Args:
            response_text: Model's generated response
            
        Returns:
            List of extracted tool calls
        """
        tool_calls = []
        
        # Parse for XML-like tool tags
        import re
        
        # Pattern: <tool name="...">...</tool>
        pattern = r'<tool\s+name=["\']([^"\']+)["\']>(.*?)</tool>'
        matches = re.findall(pattern, response_text, re.DOTALL)
        
        for tool_name, tool_args in matches:
            tool_calls.append({
                "type": "tool_call",
                "name": tool_name,
                "args": tool_args.strip(),
            })
        
        # Pattern: [TOOL: name(args)]
        pattern = r'\[TOOL:\s*(\w+)\((.*?)\)\]'
        matches = re.findall(pattern, response_text)
        
        for tool_name, tool_args in matches:
            tool_calls.append({
                "type": "tool_call",
                "name": tool_name,
                "args": tool_args.strip(),
            })
        
        return tool_calls
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of all inference metrics"""
        if not self.metrics_history:
            return {"message": "No metrics recorded yet"}
        
        total_latency = sum(m.latency_seconds for m in self.metrics_history)
        total_tokens = sum(m.generated_tokens for m in self.metrics_history)
        avg_tokens_per_sec = total_tokens / total_latency if total_latency > 0 else 0
        
        return {
            "num_inferences": len(self.metrics_history),
            "total_latency_seconds": total_latency,
            "average_latency_seconds": total_latency / len(self.metrics_history),
            "total_generated_tokens": total_tokens,
            "average_tokens_per_second": avg_tokens_per_sec,
            "peak_memory_mb": max(m.memory_peak_mb for m in self.metrics_history),
            "average_memory_mb": sum(m.memory_allocated_mb for m in self.metrics_history) / len(self.metrics_history),
        }
    
    def save_metrics(self, filepath: str):
        """Save all metrics to JSON file"""
        metrics_data = [asdict(m) for m in self.metrics_history]
        with open(filepath, "w") as f:
            json.dump(metrics_data, f, indent=2, default=str)
        logger.info(f"Metrics saved to {filepath}")
    
    def _get_device(self) -> torch.device:
        """Determine the best device to use"""
        if torch.cuda.is_available():
            logger.info(f"CUDA available. GPU: {torch.cuda.get_device_name(0)}")
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            logger.info("MPS (Apple Silicon) available")
            return torch.device("mps")
        else:
            logger.warning("No GPU available, using CPU")
            return torch.device("cpu")
    
    def _get_torch_dtype(self) -> torch.dtype:
        """Map string precision to torch dtype"""
        precision_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        dtype = precision_map.get(self.config.precision, torch.float32)
        
        # Verify device supports the dtype
        if self.device.type == "cuda":
            if self.config.precision == "bfloat16" and not torch.cuda.is_bf16_supported():
                logger.warning("bfloat16 not supported, using float16")
                dtype = torch.float16
        
        return dtype
