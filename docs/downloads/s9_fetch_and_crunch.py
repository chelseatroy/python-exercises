"""Session 9 Q&A demo: fetching (waiting) and crunching (working), timed one at a
time, with threads, with asyncio, and with processes.

Save this next to the phoenixcel/ folder from phoenixcel.zip and run:

    python3 s9_fetch_and_crunch.py

Try changing NUM_REQUESTS, the 0.05 s wait, and the prime limits to see where
each approach starts and stops paying off on your machine.
"""
import asyncio
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

from phoenixcel.src.dataframe import DataFrame

NUM_REQUESTS = 80
CITIES = ["Chicago", "Denver", "Austin", "Boston", "Seattle", "Miami", "Omaha", "Tulsa"]


# ---- Part 1: fetching (waiting) ----

def fetch(i):
    time.sleep(0.05)  # stands in for a network round trip
    return {"request": i, "city": CITIES[i % len(CITIES)]}

async def fetch_async(i):
    await asyncio.sleep(0.05)
    return {"request": i, "city": CITIES[i % len(CITIES)]}

async def fetch_all_async():
    return await asyncio.gather(*(fetch_async(i) for i in range(NUM_REQUESTS)))


# ---- Part 2: crunching (working) ----

def count_primes(limit):
    count = 0
    for n in range(2, limit):
        if all(n % d for d in range(2, int(n ** 0.5) + 1)):
            count += 1
    return count


def in_threads(limits):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(count_primes, limits))

def in_processes(limits):
    with ProcessPoolExecutor(max_workers=4) as pool:  # startup counts too
        return list(pool.map(count_primes, limits))


def timed(label, work):
    start = time.perf_counter()
    result = work()
    print(f"{label:<34}{time.perf_counter() - start:6.2f} s")
    return result


if __name__ == "__main__":
    print(f"Fetching {NUM_REQUESTS} rows, 0.05 s wait each")
    timed("  one at a time", lambda: [fetch(i) for i in range(NUM_REQUESTS)])
    with ThreadPoolExecutor(max_workers=16) as pool:
        timed("  16 threads", lambda: list(pool.map(fetch, range(NUM_REQUESTS))))
    rows = timed("  asyncio", lambda: asyncio.run(fetch_all_async()))
    df = DataFrame.from_rows(rows)
    cities = list(df.group_by("city"))
    print(f"  -> DataFrame shape {df.shape}, {len(cities)} cities")

    for limit in [2_000, 200_000]:
        limits = [limit for city in cities]
        print(f"\nCounting primes below {limit:,} once per city")
        timed("  one at a time", lambda: [count_primes(n) for n in limits])
        timed("  4 threads", lambda: in_threads(limits))
        timed("  4 processes", lambda: in_processes(limits))
