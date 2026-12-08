"""时钟层。

spec §1/§4.4：单机统一使用 Linux ``CLOCK_MONOTONIC_RAW``。所有 request lifecycle、
端到端 latency、CPU stage 时间戳都出自 :func:`now_ns`，单位 ns。
"""

import time

#: 写入事件 schema 的 ``clock_domain`` 值。
CLOCK_DOMAIN = "monotonic_raw"

_CLOCK = time.CLOCK_MONOTONIC_RAW


def now_ns():
    """当前 CLOCK_MONOTONIC_RAW 时刻（ns）。测量路径上唯一的取时函数。"""
    return time.clock_gettime_ns(_CLOCK)


def realtime_ns():
    """当前 UTC 墙钟（ns）。仅用于 run 起始锚点与人类可读的日志，不参与时延计算。"""
    return time.time_ns()


def clock_info():
    """时钟自检信息，写入 env 快照。"""
    info = time.get_clock_info("monotonic")
    return {
        "clock_domain": CLOCK_DOMAIN,
        "clock_id": int(_CLOCK),
        "resolution_ns": int(round(info.resolution * 1e9)),
        "adjustable": info.adjustable,
        "monotonic": info.monotonic,
        "t_now_ns": now_ns(),
        "t_realtime_ns": realtime_ns(),
    }
