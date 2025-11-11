"""
GPU Utilities for maximizing GPU performance
Includes ONNX Runtime optimization and GPU monitoring
"""

import logging
import numpy as np
from typing import List, Dict, Optional, Tuple
import onnxruntime as ort

logger = logging.getLogger(__name__)


def get_gpu_info() -> Dict:
    """
    Get GPU information and availability

    Returns:
        Dictionary containing GPU information
    """
    gpu_info = {
        'cuda_available': False,
        'gpu_count': 0,
        'devices': []
    }

    try:
        import pynvml
        pynvml.nvmlInit()
        gpu_count = pynvml.nvmlDeviceGetCount()
        gpu_info['gpu_count'] = gpu_count
        gpu_info['cuda_available'] = gpu_count > 0

        for i in range(gpu_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

            gpu_info['devices'].append({
                'id': i,
                'name': name if isinstance(name, str) else name.decode('utf-8'),
                'memory_total': memory_info.total / 1024**3,  # GB
                'memory_free': memory_info.free / 1024**3,    # GB
                'memory_used': memory_info.used / 1024**3     # GB
            })

        pynvml.nvmlShutdown()
    except ImportError:
        logger.warning("pynvml not available - install nvidia-ml-py3 for GPU monitoring")
    except Exception as e:
        logger.warning(f"Could not get GPU info: {e}")

    return gpu_info


def get_optimized_onnx_providers(
    use_cuda: bool = True,
    device_id: int = 0,
    arena_extend_strategy: str = 'kSameAsRequested'
) -> Tuple[List, List[Dict]]:
    """
    Get optimized ONNX Runtime execution providers with GPU acceleration

    Args:
        use_cuda: Whether to use CUDA acceleration
        device_id: GPU device ID to use
        arena_extend_strategy: Memory arena extension strategy
            - 'kSameAsRequested': Conservative, extends by exact amount needed
            - 'kNextPowerOfTwo': Aggressive, reduces fragmentation

    Returns:
        Tuple of (providers_list, providers_options_list)
    """
    providers = []
    provider_options = []

    if use_cuda:
        # Check CUDA availability
        available_providers = ort.get_available_providers()

        if 'CUDAExecutionProvider' in available_providers:
            cuda_options = {
                'device_id': device_id,
                'arena_extend_strategy': arena_extend_strategy,
                'gpu_mem_limit': 6 * 1024 * 1024 * 1024,  # 6GB for RTX 3070 (leave 2GB for system)
                'cudnn_conv_algo_search': 'EXHAUSTIVE',   # Find best conv algorithm
                'do_copy_in_default_stream': True,        # Better concurrency
                'cudnn_conv_use_max_workspace': True,     # Use more memory for better performance
                'cudnn_conv1d_pad_to_nc1d': True,         # Optimize 1D convolutions
            }

            providers.append('CUDAExecutionProvider')
            provider_options.append(cuda_options)
            logger.info(f"CUDA provider configured with device {device_id}")
        else:
            logger.warning("CUDA not available, falling back to CPU")

    # CPU as fallback
    cpu_options = {
        'arena_extend_strategy': arena_extend_strategy,
        'intra_op_num_threads': 4,  # Parallel ops within operation
        'inter_op_num_threads': 4,  # Parallel ops between operations
    }

    providers.append('CPUExecutionProvider')
    provider_options.append(cpu_options)

    return providers, provider_options


def create_optimized_session(
    model_path: str,
    use_cuda: bool = True,
    device_id: int = 0,
    enable_profiling: bool = False,
    disable_shape_inference: bool = True
) -> ort.InferenceSession:
    """
    Create an optimized ONNX Runtime session with GPU acceleration

    Args:
        model_path: Path to ONNX model
        use_cuda: Whether to use CUDA
        device_id: GPU device ID
        enable_profiling: Enable profiling for performance analysis
        disable_shape_inference: Disable shape inference for dynamic batch sizes

    Returns:
        Optimized InferenceSession
    """
    providers, provider_options = get_optimized_onnx_providers(use_cuda, device_id)

    # Session options for optimization
    sess_options = ort.SessionOptions()

    # Graph optimization level
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Enable memory pattern optimization
    sess_options.enable_mem_pattern = True

    # Enable CPU memory arena
    sess_options.enable_cpu_mem_arena = True

    # Execution mode - sequential for single request, parallel for batch
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    # Disable shape inference to allow dynamic batch sizes
    if disable_shape_inference:
        sess_options.add_session_config_entry("session.disable_prepacking", "1")
        # Suppress shape mismatch warnings for dynamic batching
        sess_options.log_severity_level = 3  # Only errors, not warnings

    # Profiling
    if enable_profiling:
        sess_options.enable_profiling = True
        sess_options.profile_file_prefix = f"onnx_profile_{model_path.split('/')[-1]}"

    # Create session
    session = ort.InferenceSession(
        model_path,
        sess_options=sess_options,
        providers=providers,
        provider_options=provider_options
    )

    # Log provider info
    actual_providers = session.get_providers()
    logger.info(f"Model loaded with providers: {actual_providers}")

    return session


def monitor_gpu_memory() -> Optional[Dict]:
    """
    Monitor current GPU memory usage

    Returns:
        Dictionary with memory stats or None if unavailable
    """
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

        stats = {
            'total_gb': memory_info.total / 1024**3,
            'used_gb': memory_info.used / 1024**3,
            'free_gb': memory_info.free / 1024**3,
            'utilization': (memory_info.used / memory_info.total) * 100
        }

        pynvml.nvmlShutdown()
        return stats
    except:
        return None


class BatchProcessor:
    """
    Batch processor for efficient GPU utilization
    """

    def __init__(self, batch_size: int = 32):
        """
        Initialize batch processor

        Args:
            batch_size: Number of items to process in each batch
        """
        self.batch_size = batch_size

    def create_batches(self, items: List, batch_size: Optional[int] = None) -> List[List]:
        """
        Split items into batches

        Args:
            items: List of items to batch
            batch_size: Override default batch size

        Returns:
            List of batches
        """
        bs = batch_size or self.batch_size
        return [items[i:i + bs] for i in range(0, len(items), bs)]

    def process_batches(self, items: List, process_fn, batch_size: Optional[int] = None) -> List:
        """
        Process items in batches using a processing function

        Args:
            items: Items to process
            process_fn: Function that processes a batch
            batch_size: Override default batch size

        Returns:
            List of all results
        """
        batches = self.create_batches(items, batch_size)
        results = []

        for batch in batches:
            batch_results = process_fn(batch)
            results.extend(batch_results)

        return results


def optimize_batch_size_for_gpu(
    model_input_size: Tuple[int, int, int],
    available_memory_gb: float = 6.0,
    safety_margin: float = 0.3
) -> int:
    """
    Calculate optimal batch size based on GPU memory and model input size

    Args:
        model_input_size: (channels, height, width) of model input
        available_memory_gb: Available GPU memory in GB
        safety_margin: Safety margin (0.3 = use 70% of available memory)

    Returns:
        Recommended batch size
    """
    # Calculate memory per sample (rough estimate)
    c, h, w = model_input_size
    bytes_per_sample = c * h * w * 4  # float32

    # Account for model weights, gradients, and activations (estimate 4x)
    memory_per_sample = bytes_per_sample * 4

    # Available memory for batching
    usable_memory = available_memory_gb * (1 - safety_margin) * 1024**3

    # Calculate batch size
    batch_size = int(usable_memory / memory_per_sample)

    # Clamp to reasonable range
    batch_size = max(1, min(batch_size, 64))

    logger.info(f"Recommended batch size: {batch_size}")
    return batch_size


if __name__ == "__main__":
    # Test GPU utilities
    logging.basicConfig(level=logging.INFO)

    gpu_info = get_gpu_info()
    print("GPU Info:", gpu_info)

    if gpu_info['cuda_available']:
        memory = monitor_gpu_memory()
        print("GPU Memory:", memory)

        # Test optimal batch size
        batch_size = optimize_batch_size_for_gpu((3, 640, 640), 6.0)
        print(f"Optimal batch size for 640x640 input: {batch_size}")