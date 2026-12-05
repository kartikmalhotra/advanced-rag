"""Measure API retrieval latency and throughput against a running deployment.

Example: python scripts/benchmark_retrieval.py --requests 100 --concurrency 10
"""
import argparse
import asyncio
import getpass
import json
import math
import os
import statistics
import time

import httpx


async def benchmark(base_url, question, request_count, concurrency, top_k, warmup, username, password):
    semaphore = asyncio.Semaphore(concurrency)
    timings = []
    failures = []
    auth = (username, password) if username else None

    async with httpx.AsyncClient(base_url=base_url.rstrip("/"), auth=auth,
                                 timeout=httpx.Timeout(180, connect=10)) as client:
        for _ in range(warmup):
            response = await client.post("/api/retrieve", json={"question": question, "top_k": top_k})
            response.raise_for_status()

        async def request(index):
            async with semaphore:
                started = time.perf_counter()
                try:
                    response = await client.post("/api/retrieve", json={
                        "question": question,
                        "top_k": top_k,
                    })
                    elapsed = time.perf_counter() - started
                    if response.is_error:
                        failures.append({"request": index, "status": response.status_code})
                    else:
                        response.json()
                        timings.append(elapsed)
                except (httpx.HTTPError, ValueError) as exc:
                    failures.append({"request": index, "error": type(exc).__name__})

        started = time.perf_counter()
        await asyncio.gather(*(request(i + 1) for i in range(request_count)))
        wall_time = time.perf_counter() - started

    ordered = sorted(timings)

    def percentile(p):
        if not ordered:
            return None
        return round(ordered[min(len(ordered) - 1, math.ceil(len(ordered) * p) - 1)] * 1000, 1)

    return {
        "endpoint": f"{base_url.rstrip('/')}/api/retrieve",
        "requests": request_count,
        "concurrency": concurrency,
        "warmup_requests": warmup,
        "succeeded": len(timings),
        "failed": len(failures),
        "wall_seconds": round(wall_time, 2),
        "throughput_per_second": round(request_count / wall_time, 2) if wall_time else 0,
        "latency_ms": {
            "mean": round(statistics.mean(timings) * 1000, 1) if timings else None,
            "p50": percentile(0.50),
            "p95": percentile(0.95),
            "p99": percentile(0.99),
        },
        "failure_samples": failures[:10],
    }


def main():
    parser = argparse.ArgumentParser(description="Load-check the RAG retrieval API")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL of the running app")
    parser.add_argument("--question", default="What are the main topics in these documents?")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--username", default=os.getenv("RAG_BENCH_USER", ""),
                        help="Basic Auth username; password is prompted or read from RAG_BENCH_PASSWORD")
    args = parser.parse_args()

    if args.requests < 1 or args.concurrency < 1 or args.top_k < 1 or args.warmup < 0:
        parser.error("--requests, --concurrency, and --top-k must be positive; --warmup cannot be negative")
    password = ""
    if args.username:
        password = os.getenv("RAG_BENCH_PASSWORD") or getpass.getpass("Basic Auth password: ")
    result = asyncio.run(benchmark(args.url, args.question, args.requests,
                                   args.concurrency, args.top_k, args.warmup, args.username, password))
    print(json.dumps(result, indent=2))
    if result["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
