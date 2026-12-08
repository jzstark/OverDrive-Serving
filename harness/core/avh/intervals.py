"""闭开区间 [a, b) 的集合运算。给 gpu idle / exploitable bubble 用。"""


def merge(intervals):
    out = []
    for a, b in sorted(i for i in intervals if i[1] > i[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def intersect(xs, ys):
    xs, ys, out, i, j = merge(xs), merge(ys), [], 0, 0
    while i < len(xs) and j < len(ys):
        a = max(xs[i][0], ys[j][0])
        b = min(xs[i][1], ys[j][1])
        if b > a:
            out.append((a, b))
        if xs[i][1] < ys[j][1]:
            i += 1
        else:
            j += 1
    return out


def complement(xs, lo, hi):
    out, cur = [], lo
    for a, b in merge(xs):
        if b <= lo or a >= hi:
            continue
        a, b = max(a, lo), min(b, hi)
        if a > cur:
            out.append((cur, a))
        cur = max(cur, b)
    if cur < hi:
        out.append((cur, hi))
    return out


def clip(xs, lo, hi):
    return merge([(max(a, lo), min(b, hi)) for a, b in xs if min(b, hi) > max(a, lo)])


def total(xs):
    return sum(b - a for a, b in merge(xs))


def subtract(xs, ys):
    """xs 减去 ys 覆盖的部分。"""
    xs = merge(xs)
    if not xs:
        return []
    lo = min(a for a, _ in xs)
    hi = max(b for _, b in xs)
    return intersect(xs, complement(ys, lo, hi))
