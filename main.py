"""Exact minimum set cover, fastest-first.

Per instance: drop dominated subsets, force essential subsets, then
iterative-deepening decision search from a lower bound (size bound and
incompatible-element packing bound) to a greedy upper bound. The
decision search branches on the uncovered element with the fewest
covering subsets and prunes with a top-slots gain bound, the packing
bound, and a failed-state memo.
"""
import os
import sys
from os import listdir, makedirs, path

sys.setrecursionlimit(10000)


def solve_one(universe, masks):
    if universe == 0:
        return 0
    uniq = list({m & universe for m in masks if m & universe})
    uniq.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in uniq:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept
    cov = 0
    for m in masks:
        cov |= m
    if cov != universe:
        return -1

    # Force subsets that uniquely cover some element, repeatedly.
    forced = 0
    rem0 = universe
    while rem0:
        seen_once = 0
        seen_twice = 0
        for m in masks:
            mm = m & rem0
            seen_twice |= seen_once & mm
            seen_once |= mm
        singles = seen_once & ~seen_twice
        if not singles:
            break
        b = singles & -singles
        for m in masks:
            if m & b:
                rem0 &= ~m
                forced += 1
                break
    if not rem0:
        return forced
    universe = rem0
    uniq = list({m & universe for m in masks if m & universe})
    uniq.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in uniq:
        for k in kept:
            if m & ~k == 0:
                break
        else:
            kept.append(m)
    masks = kept

    elems = []
    u = universe
    while u:
        b = u & -u
        elems.append(b)
        u ^= b
    covering = {}
    compat = {}
    for b in elems:
        lst = [m for m in masks if m & b]
        covering[b] = lst
        c = 0
        for m in lst:
            c |= m
        compat[b] = c
    max_size = max(m.bit_count() for m in masks)
    order = sorted(elems, key=lambda b: compat[b].bit_count())

    def packing_lb(rem):
        # Greedy maximal set of pairwise-incompatible elements; each
        # needs its own subset.
        cnt = 0
        for b in order:
            if rem & b:
                cnt += 1
                rem &= ~compat[b]
                if not rem:
                    break
        return cnt

    def greedy(seed):
        rem = universe
        chosen = []
        x = seed
        noise = []
        for _ in masks:
            x = (x * 1103515245 + 12345) & 0x7fffffff
            noise.append(x % 7)
        while rem:
            pick = None
            pick_score = -1
            for i, m in enumerate(masks):
                g = (m & rem).bit_count()
                if g:
                    s = g * 8 + noise[i]
                    if s > pick_score:
                        pick_score = s
                        pick = m
            chosen.append(pick)
            rem &= ~pick
        for i in range(len(chosen) - 1, -1, -1):
            rest = 0
            for j, m in enumerate(chosen):
                if j != i:
                    rest |= m
            if rest == universe:
                chosen.pop(i)
        return len(chosen)

    lb = max(-(-universe.bit_count() // max_size), packing_lb(universe))
    ub = 10 ** 9
    for s in (1, 7, 13):
        ub = min(ub, greedy(s))
        if ub <= lb:
            break
    if ub <= lb:
        return forced + ub

    failed = {}

    def decision(rem, slots):
        if not rem:
            return True
        if slots == 0:
            return False
        pc = rem.bit_count()
        if pc > slots * max_size:
            return False
        if failed.get(rem, -1) >= slots:
            return False
        # Even the best `slots` gains must reach the uncovered count.
        gains = [0] * (max_size + 1)
        for m in masks:
            gains[(m & rem).bit_count()] += 1
        need = slots
        tot = 0
        g = max_size
        while need and g:
            take = gains[g] if gains[g] < need else need
            tot += take * g
            need -= take
            g -= 1
        if tot < pc:
            failed[rem] = slots
            return False
        if packing_lb(rem) > slots:
            failed[rem] = slots
            return False
        # Branch on the uncovered element with fewest covering subsets.
        pick_lst = None
        r = rem
        while r:
            b = r & -r
            lst = covering[b]
            if pick_lst is None or len(lst) < len(pick_lst):
                pick_lst = lst
                if len(lst) <= 2:
                    break
            r ^= b
        projs = list({m & rem for m in pick_lst})
        projs.sort(key=lambda p: -p.bit_count())
        min_gain = pc - (slots - 1) * max_size
        for p in projs:
            if p.bit_count() < min_gain:
                break
            if decision(rem & ~p, slots - 1):
                return True
        failed[rem] = slots
        return False

    for k in range(lb, ub):
        if decision(universe, k):
            return forced + k
    return forced + ub


def main():
    # Graders place one <id>.in in the input dir; answer <id>.out.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in listdir(in_dir) if n.endswith(".in"))
    makedirs(out_dir, exist_ok=True)
    for name in names:
        with open(path.join(in_dir, name), "rb") as f:
            data = list(map(int, f.read().split()))
        answers = []
        if data:
            pos = 1
            for _ in range(data[0]):
                u, m = data[pos], data[pos + 1]
                pos += 2
                masks = []
                for _ in range(m):
                    k = data[pos]
                    pos += 1
                    mask = 0
                    for e in data[pos:pos + k]:
                        mask |= 1 << e
                    pos += k
                    masks.append(mask)
                answers.append(str(solve_one((1 << u) - 1, masks)))
        with open(path.join(out_dir, name[:-3] + ".out"), "w") as f:
            if answers:
                f.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
