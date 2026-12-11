"""Single-source shortest paths, Dijkstra per distinct source.

Queries are grouped by source; one run per source answers all of its
queries and stops as soon as every target asked from that source is
settled. Distances live in a flat list reused across runs, with a stamp
list marking which entries belong to the current run.

When every edge weight is small (the many-ties shape: weights 0, 1, 2 and
a few shortcuts), Dial's bucket queue replaces the binary heap: tentative
distances never spread more than the largest edge weight past the current
minimum, so a circular bucket array of that size is an exact priority
queue with O(1) pushes and pops. Exact integer arithmetic throughout.
"""

import os
from heapq import heappop, heappush

DIAL_MAX_WEIGHT = 64


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    n, m, q = nums[0], nums[1], nums[2]
    # CSR adjacency: head offsets into flat target/weight arrays.
    head = [0] * (n + 1)
    max_w = 0
    i = 3
    for _ in range(m):
        head[nums[i] + 1] += 1
        if nums[i + 2] > max_w:
            max_w = nums[i + 2]
        i += 3
    for u in range(n):
        head[u + 1] += head[u]
    to = [0] * m
    wt = [0] * m
    cursor = head[:-1][:]
    i = 3
    for _ in range(m):
        u = nums[i]
        pos = cursor[u]
        to[pos] = nums[i + 1]
        wt[pos] = nums[i + 2]
        cursor[u] = pos + 1
        i += 3
    answers = [0] * q
    by_source = {}
    for qi in range(q):
        s = nums[i]
        t = nums[i + 1]
        i += 2
        if s == t:
            answers[qi] = 0
        else:
            by_source.setdefault(s, []).append((t, qi))

    dist = [0] * n
    stamp = [0] * n
    run = 0
    use_dial = max_w <= DIAL_MAX_WEIGHT
    for s, targets in by_source.items():
        run += 1
        wanted = {}
        for t, qi in targets:
            wanted.setdefault(t, []).append(qi)
        remaining = len(wanted)
        dist[s] = 0
        stamp[s] = run
        if use_dial:
            size = max_w + 1
            buckets = [[] for _ in range(size)]
            buckets[0].append(s)
            queued = 1
            cur = 0
            while queued and remaining:
                bucket = buckets[cur % size]
                if not bucket:
                    cur += 1
                    continue
                u = bucket.pop()
                queued -= 1
                if stamp[u] != run or dist[u] != cur:
                    continue
                hit = wanted.pop(u, None)
                if hit is not None:
                    for qi in hit:
                        answers[qi] = cur
                    remaining -= 1
                    if not remaining:
                        break
                for pos in range(head[u], head[u + 1]):
                    v = to[pos]
                    nd = cur + wt[pos]
                    if stamp[v] != run or nd < dist[v]:
                        stamp[v] = run
                        dist[v] = nd
                        buckets[nd % size].append(v)
                        queued += 1
        else:
            heap = [(0, s)]
            push = heappush
            pop = heappop
            while heap and remaining:
                d, u = pop(heap)
                if stamp[u] != run or d != dist[u]:
                    continue
                hit = wanted.pop(u, None)
                if hit is not None:
                    for qi in hit:
                        answers[qi] = d
                    remaining -= 1
                    if not remaining:
                        break
                for pos in range(head[u], head[u + 1]):
                    v = to[pos]
                    nd = d + wt[pos]
                    if stamp[v] != run or nd < dist[v]:
                        stamp[v] = run
                        dist[v] = nd
                        push(heap, (nd, v))
        for qlist in wanted.values():
            for qi in qlist:
                answers[qi] = -1
    return "\n".join(map(str, answers)) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
            f.write(solve(data))


if __name__ == "__main__":
    main()
