"""Statistics helpers. One of these functions is buggy."""


def mean(nums):
    return sum(nums) / len(nums)


def median(nums):
    s = sorted(nums)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    return s[n // 2]


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def running_sum(nums):
    total = 0
    out = []
    for x in nums:
        total += x
        out.append(total)
    return out
