import argparse
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from typing import Any

import httpx
import numpy as np
import psutil


def load_texts(path: str) -> list[str]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Texts file not found: {path}")

    texts = [line.strip() for line in file_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise ValueError("No texts found in texts file")
    return texts


class ProcessSampler:
    def __init__(self, pid: int, interval: float = 0.2) -> None:
        self.pid = pid
        self.interval = interval
        self._stop_event = Event()
        self._thread: Thread | None = None
        self.cpu_samples: list[float] = []
        self.memory_samples_mb: list[float] = []

    def start(self) -> None:
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        process = psutil.Process(self.pid)
        process.cpu_percent(interval=None)

        while not self._stop_event.is_set():
            try:
                cpu = process.cpu_percent(interval=None)
                mem_mb = process.memory_info().rss / (1024 * 1024)
                self.cpu_samples.append(cpu)
                self.memory_samples_mb.append(mem_mb)
            except psutil.Error:
                break

            time.sleep(self.interval)

    def stop(self) -> dict[str, float | None]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

        if not self.cpu_samples or not self.memory_samples_mb:
            return {
                "cpu_avg_percent": None,
                "cpu_max_percent": None,
                "memory_avg_mb": None,
                "memory_max_mb": None,
            }

        return {
            "cpu_avg_percent": round(sum(self.cpu_samples) / len(self.cpu_samples), 2),
            "cpu_max_percent": round(max(self.cpu_samples), 2),
            "memory_avg_mb": round(sum(self.memory_samples_mb) / len(self.memory_samples_mb), 2),
            "memory_max_mb": round(max(self.memory_samples_mb), 2),
        }


async def make_request(
    client: httpx.AsyncClient,
    url: str,
    text: str,
) -> tuple[float, bool, str | None]:
    start = time.perf_counter()

    try:
        response = await client.post(url, json={"text": text})
        latency_ms = (time.perf_counter() - start) * 1000

        if response.status_code != 200:
            return latency_ms, False, f"HTTP {response.status_code}: {response.text}"

        data = response.json()
        if "embedding" not in data or not isinstance(data["embedding"], list):
            return latency_ms, False, "Invalid response format"

        return latency_ms, True, None

    except Exception as exc:
        latency_ms = (time.perf_counter() - start) * 1000
        return latency_ms, False, str(exc)


async def run_benchmark(
    url: str,
    texts: list[str],
    total_requests: int,
    concurrency: int,
    timeout: float,
) -> dict[str, Any]:
    latencies: list[float] = []
    errors: list[str] = []
    success_count = 0

    semaphore = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_keepalive_connections=concurrency, max_connections=concurrency)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        async def worker(index: int) -> None:
            nonlocal success_count

            text = texts[index % len(texts)]
            async with semaphore:
                latency_ms, ok, error = await make_request(client, url, text)
                latencies.append(latency_ms)
                if ok:
                    success_count += 1
                elif error is not None:
                    errors.append(error)

        started_at = time.perf_counter()
        await asyncio.gather(*(worker(i) for i in range(total_requests)))
        total_time_sec = time.perf_counter() - started_at

    latency_array = np.array(latencies, dtype=float)

    results = {
        "total_requests": total_requests,
        "successful_requests": success_count,
        "failed_requests": total_requests - success_count,
        "success_rate": round(success_count / total_requests, 4) if total_requests else 0.0,
        "total_time_sec": round(total_time_sec, 4),
        "rps": round(success_count / total_time_sec, 2) if total_time_sec > 0 else 0.0,
        "latency_p50_ms": round(float(np.percentile(latency_array, 50)), 2) if len(latency_array) else None,
        "latency_p95_ms": round(float(np.percentile(latency_array, 95)), 2) if len(latency_array) else None,
        "latency_p99_ms": round(float(np.percentile(latency_array, 99)), 2) if len(latency_array) else None,
        "latency_mean_ms": round(float(np.mean(latency_array)), 2) if len(latency_array) else None,
        "latency_min_ms": round(float(np.min(latency_array)), 2) if len(latency_array) else None,
        "latency_max_ms": round(float(np.max(latency_array)), 2) if len(latency_array) else None,
        "sample_errors": errors[:5],
    }
    return results


async def warmup(url: str, texts: list[str], timeout: float, requests_count: int = 5) -> None:
    async with httpx.AsyncClient(timeout=timeout) as client:
        for i in range(requests_count):
            await client.post(url, json={"text": texts[i % len(texts)]})


def save_results(results: dict[str, Any], output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = out_dir / f"benchmark_{timestamp}.json"
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark for embedding inference service")
    parser.add_argument("--url", default="http://127.0.0.1:8000/embed", help="Service embed endpoint")
    parser.add_argument("--texts", default="benchmark/texts.txt", help="Path to file with benchmark texts")
    parser.add_argument("--requests", type=int, default=100, dest="total_requests", help="Total number of requests")
    parser.add_argument("--concurrency", type=int, default=10, help="Number of concurrent requests")
    parser.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout in seconds")
    parser.add_argument("--pid", type=int, default=None, help="PID of service process for CPU/RAM sampling")
    parser.add_argument("--output-dir", default="benchmark/results", help="Directory to save benchmark results")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    texts = load_texts(args.texts)

    sampler = None
    if args.pid is not None:
        sampler = ProcessSampler(pid=args.pid, interval=0.2)

    print("Warming up service...")
    await warmup(args.url, texts, args.timeout)

    if sampler is not None:
        sampler.start()

    print("Running benchmark...")
    results = await run_benchmark(
        url=args.url,
        texts=texts,
        total_requests=args.total_requests,
        concurrency=args.concurrency,
        timeout=args.timeout,
    )

    resource_metrics = {
        "cpu_avg_percent": None,
        "cpu_max_percent": None,
        "memory_avg_mb": None,
        "memory_max_mb": None,
    }
    if sampler is not None:
        resource_metrics = sampler.stop()

    results["resource_metrics"] = resource_metrics

    output_path = save_results(results, args.output_dir)

    print("\n=== Benchmark results ===")
    print(f"Total requests:      {results['total_requests']}")
    print(f"Successful requests: {results['successful_requests']}")
    print(f"Failed requests:     {results['failed_requests']}")
    print(f"Success rate:        {results['success_rate'] * 100:.2f}%")
    print(f"Total time (sec):    {results['total_time_sec']}")
    print(f"RPS:                 {results['rps']}")
    print(f"Latency P50 (ms):    {results['latency_p50_ms']}")
    print(f"Latency P95 (ms):    {results['latency_p95_ms']}")
    print(f"Latency P99 (ms):    {results['latency_p99_ms']}")
    print(f"Latency mean (ms):   {results['latency_mean_ms']}")
    print(f"Latency min (ms):    {results['latency_min_ms']}")
    print(f"Latency max (ms):    {results['latency_max_ms']}")
    print(f"CPU avg (%):         {resource_metrics['cpu_avg_percent']}")
    print(f"CPU max (%):         {resource_metrics['cpu_max_percent']}")
    print(f"Memory avg (MB):     {resource_metrics['memory_avg_mb']}")
    print(f"Memory max (MB):     {resource_metrics['memory_max_mb']}")
    print(f"Saved to:            {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
