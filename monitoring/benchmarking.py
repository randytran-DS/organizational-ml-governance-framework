"""
Performance Benchmarking Module
===============================

Comprehensive benchmarking for ML models including:
- Inference latency benchmarks
- Throughput measurements
- Memory usage profiling
- Scalability analysis
- Comparative benchmarks

Author: Randy Tran
"""

import logging
import json
import time
import tracemalloc
import statistics
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Callable, Tuple
from dataclasses import dataclass, field, asdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import threading

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class LatencyMetrics:
    """Latency measurement results."""
    count: int
    mean_ms: float
    median_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    p999_ms: float


@dataclass
class ThroughputMetrics:
    """Throughput measurement results."""
    total_requests: int
    total_duration_seconds: float
    requests_per_second: float
    avg_latency_ms: float
    errors: int
    error_rate: float


@dataclass
class MemoryMetrics:
    """Memory usage measurement results."""
    peak_memory_mb: float
    avg_memory_mb: float
    memory_before_mb: float
    memory_after_mb: float
    memory_delta_mb: float


@dataclass
class BenchmarkResult:
    """Complete benchmark result."""
    benchmark_id: str
    model_id: str
    timestamp: str
    config: Dict[str, Any]
    latency: Optional[Dict[str, float]] = None
    throughput: Optional[Dict[str, float]] = None
    memory: Optional[Dict[str, float]] = None
    scalability: Optional[Dict[str, Any]] = None
    custom_metrics: Dict[str, Any] = field(default_factory=dict)
    passed: bool = True
    failures: List[str] = field(default_factory=list)


class PerformanceBenchmark:
    """
    Performance benchmarking suite for ML models.
    
    Provides comprehensive benchmarking capabilities including latency,
    throughput, memory, and scalability analysis.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.bench_config = config.get('benchmarking', {})
        self.storage_path = Path(self.bench_config.get('storage_path', 'metadata/benchmarks.json'))
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Default thresholds
        self.default_thresholds = {
            'max_latency_p99_ms': 500.0,
            'max_latency_p95_ms': 200.0,
            'min_throughput_rps': 100.0,
            'max_memory_mb': 1024.0,
            'max_error_rate': 0.01,
        }
        self.thresholds = {**self.default_thresholds, **self.bench_config.get('thresholds', {})}
        
        # Default benchmark config
        self.default_warmup_iterations = 10
        self.default_iterations = 1000
        self.default_concurrent_users = [1, 10, 50, 100]
        
        self.benchmarks: Dict[str, Dict[str, Any]] = self._load_benchmarks()
        logger.info("PerformanceBenchmark initialized")
    
    def _load_benchmarks(self) -> Dict[str, Dict[str, Any]]:
        """Load benchmarks from storage."""
        if self.storage_path.exists():
            with open(self.storage_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_benchmarks(self):
        """Save benchmarks to storage."""
        with open(self.storage_path, 'w') as f:
            json.dump(self.benchmarks, f, indent=2, default=str)
        logger.info(f"Benchmarks saved to: {self.storage_path}")
    
    def benchmark_latency(
        self,
        predict_fn: Callable,
        sample_input: Any,
        iterations: int = None,
        warmup_iterations: int = None,
        model_id: str = "unknown"
    ) -> LatencyMetrics:
        """
        Benchmark inference latency.
        
        Args:
            predict_fn: Prediction function to benchmark
            sample_input: Sample input for predictions
            iterations: Number of iterations
            warmup_iterations: Number of warmup iterations
            model_id: Model identifier
        
        Returns:
            LatencyMetrics with detailed latency statistics
        """
        iterations = iterations or self.default_iterations
        warmup_iterations = warmup_iterations or self.default_warmup_iterations
        
        logger.info(f"Starting latency benchmark for {model_id}: {iterations} iterations")
        
        # Warmup
        for _ in range(warmup_iterations):
            try:
                predict_fn(sample_input)
            except Exception as e:
                logger.warning(f"Warmup prediction failed: {e}")
        
        # Measure latencies
        latencies = []
        errors = 0
        
        for _ in range(iterations):
            start_time = time.perf_counter()
            try:
                predict_fn(sample_input)
            except Exception as e:
                errors += 1
                logger.debug(f"Prediction failed: {e}")
                continue
            end_time = time.perf_counter()
            latencies.append((end_time - start_time) * 1000)  # Convert to ms
        
        if not latencies:
            raise RuntimeError("No successful predictions during benchmark")
        
        # Calculate statistics
        latencies_sorted = sorted(latencies)
        
        metrics = LatencyMetrics(
            count=len(latencies),
            mean_ms=statistics.mean(latencies),
            median_ms=statistics.median(latencies),
            std_ms=statistics.stdev(latencies) if len(latencies) > 1 else 0,
            min_ms=min(latencies),
            max_ms=max(latencies),
            p50_ms=latencies_sorted[int(len(latencies_sorted) * 0.50)],
            p90_ms=latencies_sorted[int(len(latencies_sorted) * 0.90)],
            p95_ms=latencies_sorted[int(len(latencies_sorted) * 0.95)],
            p99_ms=latencies_sorted[int(len(latencies_sorted) * 0.99)],
            p999_ms=latencies_sorted[int(len(latencies_sorted) * 0.999)] if len(latencies_sorted) > 1000 else latencies_sorted[-1]
        )
        
        logger.info(f"Latency benchmark complete: mean={metrics.mean_ms:.2f}ms, p99={metrics.p99_ms:.2f}ms")
        return metrics
    
    def benchmark_throughput(
        self,
        predict_fn: Callable,
        sample_input: Any,
        duration_seconds: float = 60.0,
        num_workers: int = 10,
        model_id: str = "unknown"
    ) -> ThroughputMetrics:
        """
        Benchmark throughput under load.
        
        Args:
            predict_fn: Prediction function to benchmark
            sample_input: Sample input for predictions
            duration_seconds: Duration of benchmark
            num_workers: Number of concurrent workers
            model_id: Model identifier
        
        Returns:
            ThroughputMetrics with throughput statistics
        """
        logger.info(f"Starting throughput benchmark for {model_id}: {num_workers} workers, {duration_seconds}s")
        
        results = {'requests': 0, 'errors': 0, 'latencies': []}
        stop_flag = threading.Event()
        
        def worker():
            while not stop_flag.is_set():
                start_time = time.perf_counter()
                try:
                    predict_fn(sample_input)
                    results['requests'] += 1
                except Exception:
                    results['errors'] += 1
                    continue
                end_time = time.perf_counter()
                results['latencies'].append((end_time - start_time) * 1000)
        
        # Start workers
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(worker) for _ in range(num_workers)]
            
            # Run for specified duration
            time.sleep(duration_seconds)
            stop_flag.set()
            
            # Wait for completion
            for future in futures:
                future.result()
        
        total_duration = time.time() - start_time
        
        metrics = ThroughputMetrics(
            total_requests=results['requests'],
            total_duration_seconds=total_duration,
            requests_per_second=results['requests'] / total_duration,
            avg_latency_ms=statistics.mean(results['latencies']) if results['latencies'] else 0,
            errors=results['errors'],
            error_rate=results['errors'] / (results['requests'] + results['errors']) if (results['requests'] + results['errors']) > 0 else 0
        )
        
        logger.info(f"Throughput benchmark complete: {metrics.requests_per_second:.2f} req/s")
        return metrics
    
    def benchmark_memory(
        self,
        predict_fn: Callable,
        sample_input: Any,
        iterations: int = 100,
        model_id: str = "unknown"
    ) -> MemoryMetrics:
        """
        Benchmark memory usage.
        
        Args:
            predict_fn: Prediction function to benchmark
            sample_input: Sample input for predictions
            iterations: Number of iterations
            model_id: Model identifier
        
        Returns:
            MemoryMetrics with memory statistics
        """
        logger.info(f"Starting memory benchmark for {model_id}")
        
        # Start memory tracking
        tracemalloc.start()
        
        # Measure before
        snapshot_before = tracemalloc.take_snapshot()
        memory_before = tracemalloc.get_traced_memory()[0] / (1024 * 1024)  # MB
        
        memory_readings = [memory_before]
        
        # Run predictions
        for _ in range(iterations):
            predict_fn(sample_input)
            current_memory = tracemalloc.get_traced_memory()[0] / (1024 * 1024)
            memory_readings.append(current_memory)
        
        # Measure after
        snapshot_after = tracemalloc.take_snapshot()
        memory_after = tracemalloc.get_traced_memory()[0] / (1024 * 1024)
        peak_memory = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
        
        tracemalloc.stop()
        
        metrics = MemoryMetrics(
            peak_memory_mb=peak_memory,
            avg_memory_mb=statistics.mean(memory_readings),
            memory_before_mb=memory_before,
            memory_after_mb=memory_after,
            memory_delta_mb=memory_after - memory_before
        )
        
        logger.info(f"Memory benchmark complete: peak={metrics.peak_memory_mb:.2f}MB")
        return metrics
    
    def benchmark_scalability(
        self,
        predict_fn: Callable,
        sample_input: Any,
        concurrent_users: List[int] = None,
        duration_per_test: float = 10.0,
        model_id: str = "unknown"
    ) -> Dict[str, Any]:
        """
        Benchmark scalability across different concurrency levels.
        
        Args:
            predict_fn: Prediction function to benchmark
            sample_input: Sample input for predictions
            concurrent_users: List of concurrency levels to test
            duration_per_test: Duration per concurrency level
            model_id: Model identifier
        
        Returns:
            Scalability analysis results
        """
        concurrent_users = concurrent_users or self.default_concurrent_users
        logger.info(f"Starting scalability benchmark for {model_id}")
        
        results = {
            'model_id': model_id,
            'concurrency_levels': [],
            'optimal_concurrency': None,
            'max_throughput': 0,
            'saturation_point': None
        }
        
        for num_users in concurrent_users:
            logger.info(f"Testing with {num_users} concurrent users")
            
            throughput = self.benchmark_throughput(
                predict_fn=predict_fn,
                sample_input=sample_input,
                duration_seconds=duration_per_test,
                num_workers=num_users,
                model_id=model_id
            )
            
            level_result = {
                'concurrent_users': num_users,
                'requests_per_second': throughput.requests_per_second,
                'avg_latency_ms': throughput.avg_latency_ms,
                'error_rate': throughput.error_rate
            }
            results['concurrency_levels'].append(level_result)
            
            # Track max throughput
            if throughput.requests_per_second > results['max_throughput']:
                results['max_throughput'] = throughput.requests_per_second
                results['optimal_concurrency'] = num_users
        
        # Find saturation point (where throughput stops increasing significantly)
        for i in range(1, len(results['concurrency_levels'])):
            prev_rps = results['concurrency_levels'][i-1]['requests_per_second']
            curr_rps = results['concurrency_levels'][i]['requests_per_second']
            improvement = (curr_rps - prev_rps) / prev_rps if prev_rps > 0 else 0
            
            if improvement < 0.05:  # Less than 5% improvement
                results['saturation_point'] = results['concurrency_levels'][i-1]['concurrent_users']
                break
        
        logger.info(f"Scalability benchmark complete: optimal={results['optimal_concurrency']} users")
        return results
    
    def run_full_benchmark(
        self,
        model_id: str,
        predict_fn: Callable,
        sample_input: Any,
        config: Dict[str, Any] = None,
        include_memory: bool = True,
        include_scalability: bool = True
    ) -> BenchmarkResult:
        """
        Run comprehensive benchmark suite.
        
        Args:
            model_id: Model identifier
            predict_fn: Prediction function to benchmark
            sample_input: Sample input for predictions
            config: Custom benchmark configuration
            include_memory: Whether to include memory benchmark
            include_scalability: Whether to include scalability benchmark
        
        Returns:
            Complete BenchmarkResult
        """
        bench_config = config or {}
        benchmark_id = f"bench-{model_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        logger.info(f"Starting full benchmark for {model_id}")
        
        result = BenchmarkResult(
            benchmark_id=benchmark_id,
            model_id=model_id,
            timestamp=datetime.now().isoformat(),
            config=bench_config
        )
        
        # Latency benchmark
        try:
            latency = self.benchmark_latency(
                predict_fn=predict_fn,
                sample_input=sample_input,
                iterations=bench_config.get('iterations', self.default_iterations),
                warmup_iterations=bench_config.get('warmup_iterations', self.default_warmup_iterations),
                model_id=model_id
            )
            result.latency = asdict(latency)
            
            # Check thresholds
            if latency.p99_ms > self.thresholds['max_latency_p99_ms']:
                result.failures.append(f"P99 latency ({latency.p99_ms:.2f}ms) exceeds threshold ({self.thresholds['max_latency_p99_ms']}ms)")
                result.passed = False
            
            if latency.p95_ms > self.thresholds['max_latency_p95_ms']:
                result.failures.append(f"P95 latency ({latency.p95_ms:.2f}ms) exceeds threshold ({self.thresholds['max_latency_p95_ms']}ms)")
                result.passed = False
        except Exception as e:
            result.failures.append(f"Latency benchmark failed: {str(e)}")
            result.passed = False
        
        # Throughput benchmark
        try:
            throughput = self.benchmark_throughput(
                predict_fn=predict_fn,
                sample_input=sample_input,
                duration_seconds=bench_config.get('duration_seconds', 30.0),
                num_workers=bench_config.get('num_workers', 10),
                model_id=model_id
            )
            result.throughput = asdict(throughput)
            
            # Check thresholds
            if throughput.requests_per_second < self.thresholds['min_throughput_rps']:
                result.failures.append(f"Throughput ({throughput.requests_per_second:.2f} rps) below threshold ({self.thresholds['min_throughput_rps']} rps)")
                result.passed = False
            
            if throughput.error_rate > self.thresholds['max_error_rate']:
                result.failures.append(f"Error rate ({throughput.error_rate:.2%}) exceeds threshold ({self.thresholds['max_error_rate']:.2%})")
                result.passed = False
        except Exception as e:
            result.failures.append(f"Throughput benchmark failed: {str(e)}")
            result.passed = False
        
        # Memory benchmark
        if include_memory:
            try:
                memory = self.benchmark_memory(
                    predict_fn=predict_fn,
                    sample_input=sample_input,
                    iterations=bench_config.get('memory_iterations', 100),
                    model_id=model_id
                )
                result.memory = asdict(memory)
                
                # Check thresholds
                if memory.peak_memory_mb > self.thresholds['max_memory_mb']:
                    result.failures.append(f"Peak memory ({memory.peak_memory_mb:.2f}MB) exceeds threshold ({self.thresholds['max_memory_mb']}MB)")
                    result.passed = False
            except Exception as e:
                result.failures.append(f"Memory benchmark failed: {str(e)}")
        
        # Scalability benchmark
        if include_scalability:
            try:
                scalability = self.benchmark_scalability(
                    predict_fn=predict_fn,
                    sample_input=sample_input,
                    concurrent_users=bench_config.get('concurrent_users', self.default_concurrent_users),
                    duration_per_test=bench_config.get('duration_per_test', 10.0),
                    model_id=model_id
                )
                result.scalability = scalability
            except Exception as e:
                result.failures.append(f"Scalability benchmark failed: {str(e)}")
        
        # Save results
        self.benchmarks[benchmark_id] = asdict(result)
        self._save_benchmarks()
        
        logger.info(f"Full benchmark complete for {model_id}: passed={result.passed}")
        return result
    
    def compare_benchmarks(
        self,
        benchmark_ids: List[str]
    ) -> Dict[str, Any]:
        """
        Compare multiple benchmark results.
        
        Args:
            benchmark_ids: List of benchmark IDs to compare
        
        Returns:
            Comparison analysis
        """
        comparison = {
            'benchmarks': [],
            'latency_comparison': {},
            'throughput_comparison': {},
            'memory_comparison': {},
            'winner': None
        }
        
        for bench_id in benchmark_ids:
            if bench_id in self.benchmarks:
                comparison['benchmarks'].append(self.benchmarks[bench_id])
        
        if len(comparison['benchmarks']) < 2:
            return comparison
        
        # Compare latencies
        latencies = [(b['model_id'], b['latency']['mean_ms']) for b in comparison['benchmarks'] if b.get('latency')]
        if latencies:
            comparison['latency_comparison'] = {
                'fastest': min(latencies, key=lambda x: x[1]),
                'slowest': max(latencies, key=lambda x: x[1]),
                'all': sorted(latencies, key=lambda x: x[1])
            }
        
        # Compare throughput
        throughputs = [(b['model_id'], b['throughput']['requests_per_second']) for b in comparison['benchmarks'] if b.get('throughput')]
        if throughputs:
            comparison['throughput_comparison'] = {
                'highest': max(throughputs, key=lambda x: x[1]),
                'lowest': min(throughputs, key=lambda x: x[1]),
                'all': sorted(throughputs, key=lambda x: x[1], reverse=True)
            }
        
        # Compare memory
        memories = [(b['model_id'], b['memory']['peak_memory_mb']) for b in comparison['benchmarks'] if b.get('memory')]
        if memories:
            comparison['memory_comparison'] = {
                'lowest': min(memories, key=lambda x: x[1]),
                'highest': max(memories, key=lambda x: x[1]),
                'all': sorted(memories, key=lambda x: x[1])
            }
        
        # Determine overall winner (lowest latency + highest throughput)
        scores = {}
        for b in comparison['benchmarks']:
            if b.get('latency') and b.get('throughput'):
                # Normalize and combine scores
                latency_score = 1 / b['latency']['mean_ms']  # Lower is better
                throughput_score = b['throughput']['requests_per_second']  # Higher is better
                scores[b['model_id']] = latency_score * throughput_score
        
        if scores:
            comparison['winner'] = max(scores, key=scores.get)
        
        return comparison
    
    def get_benchmark(self, benchmark_id: str) -> Optional[Dict[str, Any]]:
        """Get benchmark by ID."""
        return self.benchmarks.get(benchmark_id)
    
    def list_benchmarks(
        self,
        model_id: str = None,
        passed_only: bool = False
    ) -> List[Dict[str, Any]]:
        """List benchmarks, optionally filtered."""
        benchmarks = list(self.benchmarks.values())
        
        if model_id:
            benchmarks = [b for b in benchmarks if b['model_id'] == model_id]
        if passed_only:
            benchmarks = [b for b in benchmarks if b['passed']]
        
        return sorted(benchmarks, key=lambda x: x['timestamp'], reverse=True)
    
    def print_summary(self, benchmark_id: str):
        """Print benchmark summary."""
        benchmark = self.get_benchmark(benchmark_id)
        if not benchmark:
            print(f"Benchmark {benchmark_id} not found")
            return
        
        print("\n" + "="*60)
        print(f"PERFORMANCE BENCHMARK: {benchmark['model_id']}")
        print("="*60)
        print(f"\nBenchmark ID: {benchmark['benchmark_id']}")
        print(f"Timestamp: {benchmark['timestamp']}")
        print(f"Status: {'PASSED' if benchmark['passed'] else 'FAILED'}")
        
        if benchmark.get('latency'):
            l = benchmark['latency']
            print("\nLatency Metrics:")
            print(f"  Mean: {l['mean_ms']:.2f}ms")
            print(f"  Median: {l['median_ms']:.2f}ms")
            print(f"  P95: {l['p95_ms']:.2f}ms")
            print(f"  P99: {l['p99_ms']:.2f}ms")
            print(f"  Std Dev: {l['std_ms']:.2f}ms")
        
        if benchmark.get('throughput'):
            t = benchmark['throughput']
            print("\nThroughput Metrics:")
            print(f"  Requests/sec: {t['requests_per_second']:.2f}")
            print(f"  Total Requests: {t['total_requests']}")
            print(f"  Error Rate: {t['error_rate']:.2%}")
        
        if benchmark.get('memory'):
            m = benchmark['memory']
            print("\nMemory Metrics:")
            print(f"  Peak: {m['peak_memory_mb']:.2f}MB")
            print(f"  Average: {m['avg_memory_mb']:.2f}MB")
            print(f"  Delta: {m['memory_delta_mb']:.2f}MB")
        
        if benchmark.get('scalability'):
            s = benchmark['scalability']
            print("\nScalability:")
            print(f"  Optimal Concurrency: {s['optimal_concurrency']}")
            print(f"  Max Throughput: {s['max_throughput']:.2f} rps")
            if s['saturation_point']:
                print(f"  Saturation Point: {s['saturation_point']} users")
        
        if benchmark.get('failures'):
            print(f"\nFailures:")
            for f in benchmark['failures']:
                print(f"  - {f}")
        
        print("="*60)


def main():
    """Main entry point."""
    import yaml
    
    config_path = Path('configs/config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize benchmark
    bench = PerformanceBenchmark(config)
    
    # Create a dummy predict function for demo
    def dummy_predict(x):
        time.sleep(0.001)  # Simulate 1ms inference
        return {'prediction': 1, 'probability': 0.95}
    
    # Run full benchmark
    result = bench.run_full_benchmark(
        model_id='xgboost-v1',
        predict_fn=dummy_predict,
        sample_input={'feature1': 1.0, 'feature2': 2.0},
        config={
            'iterations': 100,
            'duration_seconds': 5,
            'num_workers': 5
        },
        include_scalability=False
    )
    
    # Print summary
    bench.print_summary(result.benchmark_id)


if __name__ == '__main__':
    main()