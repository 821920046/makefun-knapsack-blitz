"""0/1 knapsack exact solver for the make.fun blitz bounty.

Reads a batch of cases from /input/<id>.in (the only file in /input) and
writes one answer per case to /output/<id>.out.

Input format: first line T, then per case a line "N W", then N lines
"weight value".  Answers are the maximum total value, one per line.

Every case meets at least one of four bounds, each with a fast exact
method; the solver picks the cheapest applicable one per case:
  (1) n*W <= 2,000,000      -> DP over capacities
  (2) n*total_value <= 2M   -> DP over values
  (3) n <= 30               -> meet in the middle
  (4) total weight <= W     -> everything fits, sum the values

Speed notes (the bounty ranks by CPU time):
  - weight/value DPs use list-comprehension slice updates, which run the
    inner loop at C speed instead of a Python for-loop; each update zips
    the snapshot dp[k:] against dp itself, so it reads only pre-item
    states with no generator and no extra list copy;
  - before a weight DP, items are compressed per weight: for weight w only
    the best W//w items by value can ever be used (any optimal solution can
    swap a lower-value same-weight item for a higher-value one it skipped),
    which collapses the N=20000, W=60 case from 20000 items to ~250;
  - value-0 items and items heavier than W are dropped up front.
"""

import os
from bisect import bisect_right

INF = 1 << 62


def weight_dp(items, W):
    """DP over capacities. dp[c] = best value with capacity c.

    The comprehension zips the snapshot dp[w:] against dp itself: dp is
    not mutated while the new list is built (the slice assignment lands
    afterwards), so every b is the pre-item state. Zipping dp directly
    avoids both the generator and the extra dp[:W+1-w] copy the naive
    form needs, which is ~20% faster on the 1.2M-cell cases.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        dp[w:] = [max(a, b + v) for a, b in zip(dp[w:], dp)]
    return dp[W]


def value_dp(items, W, total_v):
    """DP over values. dp[v] = least weight achieving value v.

    Same trick as weight_dp: zip the snapshot dp[v:] against dp itself,
    so the comprehension reads only pre-item states and skips the
    generator plus the extra dp[:total_v+1-v] copy.
    """
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [min(a, b + w) for a, b in zip(dp[v:], dp)]
    for v in range(total_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def meet_in_middle(items, W):
    """Split in halves, enumerate subsets, sort+prune one half, binary search."""
    n = len(items)
    half = n // 2
    left = items[:half]
    right = items[half:]

    L = [(0, 0)]
    for w, v in left:
        L += [(lw + w, lv + v) for (lw, lv) in L if lw + w <= W]
    R = [(0, 0)]
    for w, v in right:
        R += [(rw + w, rv + v) for (rw, rv) in R if rw + w <= W]

    R.sort()
    rw_list = []
    rv_list = []
    best = -1
    for w, v in R:
        if v > best:
            best = v
            rw_list.append(w)
            rv_list.append(v)

    ans = 0
    for lw, lv in L:
        i = bisect_right(rw_list, W - lw) - 1
        if i >= 0:
            tot = lv + rv_list[i]
            if tot > ans:
                ans = tot
    return ans


def compress_by_weight(items, W):
    """Keep, per weight w, only the best W//w items by value.

    Taking t items of weight w can only use the t highest-value ones, and
    t <= W//w, so anything beyond the top W//w of a weight is unusable.
    """
    groups = {}
    for w, v in items:
        g = groups.get(w)
        if g is None:
            groups[w] = [v]
        else:
            g.append(v)
    out = []
    for w, vals in groups.items():
        vals.sort(reverse=True)
        out.extend((w, v) for v in vals[:W // w])
    return out


def solve_case(items, W):
    usable = [(w, v) for (w, v) in items if w <= W and v > 0]
    if not usable:
        return 0
    m = len(usable)
    total_w = 0
    total_v = 0
    for w, v in usable:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    cost_w = m * W
    cost_v = m * total_v
    if m <= 30:
        h = m // 2
        cost_m = (1 << h) + (1 << (m - h))
        if cost_m <= cost_w and cost_m <= cost_v:
            return meet_in_middle(usable, W)
    if cost_w <= cost_v:
        return weight_dp(compress_by_weight(usable, W), W)
    return value_dp(usable, W, total_v)


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    names.sort()
    in_path = os.path.join(in_dir, names[0])
    base = names[0][:-3]
    out_path = os.path.join(out_dir, base + ".out")

    with open(in_path, "rb") as f:
        data = f.read().split()
    nums = list(map(int, data))
    t = nums[0]
    idx = 1
    out_lines = []
    for _ in range(t):
        n = nums[idx]
        W = nums[idx + 1]
        idx += 2
        items = []
        for _ in range(n):
            items.append((nums[idx], nums[idx + 1]))
            idx += 2
        out_lines.append(str(solve_case(items, W)))

    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(out_lines))
        f.write("\n")


if __name__ == "__main__":
    main()
