"""L1 采样器：NVML + psutil（spec §5.1，M0b·S4）。

跑在 harness core 进程的后台线程里，通过 core 的 Recorder 落 ``counter`` 事件。
**不进被测进程**——采样线程本身也要花 CPU，放进 adapter 就是拿探针污染被测路径。

三条口径纪律：

1. **NVML 的 GPU util 不是 GPU active time**。它是采样瞬间"过去一小段里有 kernel 在跑
   的时间占比"，粒度粗且不区分 kernel 重叠。spec §4.4 明说 NVML 采样不支撑
   kernel overlap / 精确 bubble 结论，那些只能来自 CUDA event 与 nsys/CUPTI timeline。
   本模块产出的数只作 sanity check 与功耗/占用趋势。
2. **``read_bytes`` 与 ``read_chars`` 是两个层级**（`/proc/<pid>/io`）：前者是块设备
   实际发生的读，后者是 syscall 读到的字节。二者之差就是 page cache 命中的量——
   这正是 spec §5.5 要求区分 ``page_cache`` 与 ``block_device`` 的最便宜的依据。
   把 ``read_chars`` 当 NVMe 带宽是典型误读，本模块两者都记且分名。
3. **每个探针带 coverage/calibration**：实际采样间隔（不是名义 Hz）、每次采样耗时、
   各字段是否可得。消费级卡上部分 NVML 查询不可用，缺就记 unavailable，不补零。
"""

import threading

from avh_sdk import clock


class _Probe:
    """一类探针的可用性与开销记录。"""

    def __init__(self, name):
        self.name = name
        self.ok = 0
        self.fail = 0
        self.cost_ns = []
        self.fields_ok = set()
        self.fields_failed = {}

    def record(self, cost_ns, fields):
        self.ok += 1
        self.cost_ns.append(cost_ns)
        self.fields_ok.update(fields)

    def field_failed(self, field, err):
        self.fields_failed.setdefault(field, type(err).__name__)

    def summary(self):
        cost = sorted(self.cost_ns)
        n = len(cost)
        return {
            "probe": self.name,
            "n_samples": self.ok,
            "n_failed": self.fail,
            "cost_ns_median": cost[n // 2] if n else None,
            "cost_ns_p95": cost[int(0.95 * (n - 1))] if n else None,
            "fields_available": sorted(self.fields_ok),
            "fields_unavailable": self.fields_failed,
            "coverage": ("complete" if self.ok and not self.fields_failed
                         else "partial" if self.ok else "unavailable"),
        }


class L1Sampler:
    """按 ``hz`` 采样 NVML 与若干进程，落 counter 事件。

    ``hz``：spec §5.1 默认 10Hz；能耗实验尽量 ≥50Hz。
    ``pids``：要跟踪的进程（core 自身 + adapter 子进程）。
    """

    def __init__(self, recorder, hz=10.0, pids=(), device_ids=(0,)):
        self._rec = recorder
        self._period_ns = int(1e9 / hz)
        self._hz = hz
        self._pids = list(pids)
        self._device_ids = list(device_ids)
        self._stop = threading.Event()
        self._thread = None
        self._seq = 0
        self._intervals_ns = []

        self._nvml = _Probe("nvml")
        self._psutil = _Probe("psutil_proc")
        self._handles = {}
        self._procs = {}
        self._pynvml = None
        self._psutil_mod = None

    # ---- 探针初始化（缺库不报错，只记 unavailable） ---------------------

    def _init_nvml(self):
        try:
            import pynvml
        except ImportError as e:
            self._nvml.field_failed("*", e)
            return
        try:
            pynvml.nvmlInit()
            self._pynvml = pynvml
            for d in self._device_ids:
                self._handles[d] = pynvml.nvmlDeviceGetHandleByIndex(d)
        except Exception as e:            # noqa: BLE001
            self._nvml.field_failed("nvmlInit", e)
            self._pynvml = None

    def _init_psutil(self):
        try:
            import psutil
        except ImportError as e:
            self._psutil.field_failed("*", e)
            return
        self._psutil_mod = psutil
        self._refresh_procs()

    def _refresh_procs(self):
        """把 root pid 连同其后代一并纳入。

        microscope 模式下 adapter 被 nsys 包了一层，root pid 是 nsys；只盯 root
        会把被测进程的 CPU/RSS/IO 全漏掉。子进程是 setup 之后才出现的，
        故周期性重扫而不是只在 start 时扫一次。
        """
        psutil = self._psutil_mod
        for root in self._pids:
            try:
                p = psutil.Process(root)
                targets = [p] + p.children(recursive=True)
            except Exception as e:        # noqa: BLE001
                self._psutil.field_failed("pid:%d" % root, e)
                continue
            for t in targets:
                if t.pid in self._procs:
                    continue
                try:
                    t.cpu_percent(None)   # 第一次调用只是打基准点
                    self._procs[t.pid] = t
                except Exception as e:    # noqa: BLE001
                    self._psutil.field_failed("pid:%d" % t.pid, e)

    # ---- 单次采样 -------------------------------------------------------

    def _sample_nvml(self):
        if self._pynvml is None:
            return
        n = self._pynvml
        for dev, h in self._handles.items():
            t0 = clock.now_ns()
            s, fields = {}, []

            def _try(field, fn):
                try:
                    s[field] = fn()
                    fields.append(field)
                except Exception as e:            # noqa: BLE001
                    self._nvml.field_failed(field, e)

            _try("gpu_util_pct", lambda: n.nvmlDeviceGetUtilizationRates(h).gpu)
            _try("mem_util_pct", lambda: n.nvmlDeviceGetUtilizationRates(h).memory)
            _try("mem_used_bytes", lambda: n.nvmlDeviceGetMemoryInfo(h).used)
            _try("power_mw", lambda: n.nvmlDeviceGetPowerUsage(h))
            _try("temp_c", lambda: n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU))
            _try("sm_clock_mhz", lambda: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM))
            _try("mem_clock_mhz", lambda: n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_MEM))
            _try("throttle_reasons",
                 lambda: int(n.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
            cost = clock.now_ns() - t0
            self._nvml.record(cost, fields)
            self._rec.counter(
                "nvml_sample", s.get("gpu_util_pct", -1),
                device_id=dev,
                payload={**s, "sample_seq": self._seq, "probe_cost_ns": cost,
                         "note": "NVML util 是粗粒度采样，不支撑 kernel overlap 结论"},
            )

    def _sample_procs(self):
        if self._psutil_mod is None:
            return
        for pid, p in list(self._procs.items()):
            t0 = clock.now_ns()
            s, fields = {"pid": pid}, []
            try:
                with p.oneshot():
                    s["cpu_pct"] = p.cpu_percent(None)
                    mi = p.memory_info()
                    s["rss_bytes"] = mi.rss
                    s["num_threads"] = p.num_threads()
                    fields += ["cpu_pct", "rss_bytes", "num_threads"]
                try:
                    io = p.io_counters()
                    # read_chars = syscall 层；read_bytes = 块设备层。差值 = page cache 命中
                    s.update({
                        "io_read_chars": io.read_chars,
                        "io_write_chars": io.write_chars,
                        "io_read_bytes_block": io.read_bytes,
                        "io_write_bytes_block": io.write_bytes,
                    })
                    fields += ["io_read_chars", "io_read_bytes_block"]
                except Exception as e:            # noqa: BLE001
                    self._psutil.field_failed("io_counters", e)
            except Exception as e:                # noqa: BLE001
                self._psutil.fail += 1
                self._psutil.field_failed("pid:%d" % pid, e)
                self._procs.pop(pid, None)
                continue
            cost = clock.now_ns() - t0
            self._psutil.record(cost, fields)
            self._rec.counter("proc_sample", s.get("cpu_pct", -1),
                              payload={**s, "sample_seq": self._seq,
                                       "probe_cost_ns": cost})

    # ---- 线程 -----------------------------------------------------------

    def _loop(self):
        next_t = clock.now_ns()
        last = None
        while not self._stop.is_set():
            now = clock.now_ns()
            if last is not None:
                self._intervals_ns.append(now - last)
            last = now
            self._sample_nvml()
            if self._psutil_mod is not None and self._seq % max(1, int(self._hz)) == 0:
                self._refresh_procs()          # 每秒一次，捡起新出现的子进程
            self._sample_procs()
            self._seq += 1
            next_t += self._period_ns
            sleep_s = (next_t - clock.now_ns()) / 1e9
            if sleep_s < 0:
                # 跟不上名义频率：不追赶补采，重置基准并如实记在 calibration 里
                next_t = clock.now_ns()
                sleep_s = 0
            self._stop.wait(sleep_s)

    def start(self):
        self._init_nvml()
        self._init_psutil()
        self._thread = threading.Thread(target=self._loop, name="avh-l1", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout=5.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
        return self.calibration()

    # ---- coverage / calibration（spec §5.5 最后一条） -------------------

    def calibration(self):
        iv = sorted(self._intervals_ns)
        n = len(iv)
        rec = {
            "requested_hz": self._hz,
            "n_samples": self._seq,
            "interval_ns_median": iv[n // 2] if n else None,
            "interval_ns_p95": iv[int(0.95 * (n - 1))] if n else None,
            "interval_ns_max": iv[-1] if n else None,
            "achieved_hz": (1e9 / iv[n // 2]) if n and iv[n // 2] else None,
            "probes": [self._nvml.summary(), self._psutil.summary()],
        }
        rec["total_probe_cost_ns"] = sum(
            (p["cost_ns_median"] or 0) * p["n_samples"]
            for p in rec["probes"]
        )
        return rec


def page_cache_share(df, pid=None):
    """由 ``proc_sample`` 的两个 I/O 口径给出 page cache 命中占比（spec §5.5）。

    ``read_chars`` 是 syscall 读到的字节，``read_bytes`` 是块设备层实际读的字节。
    差值即 page cache 供的量。返回 ``None`` 表示窗口内没有读——
    **不返回 0**，"没读"和"读了但全走块设备"是两回事。
    """
    s = df[(df["event_type"] == "counter")]
    s = [r.payload for r in s.itertuples() if r.payload.get("name") == "proc_sample"]
    if pid is not None:
        s = [p for p in s if p.get("pid") == pid]
    s = [p for p in s if "io_read_chars" in p]
    if len(s) < 2:
        return None
    s.sort(key=lambda p: p["sample_seq"])
    d_chars = s[-1]["io_read_chars"] - s[0]["io_read_chars"]
    d_block = s[-1]["io_read_bytes_block"] - s[0]["io_read_bytes_block"]
    if d_chars <= 0:
        return None
    return {
        "read_chars_delta": d_chars,
        "read_bytes_block_delta": d_block,
        "page_cache_bytes": max(d_chars - d_block, 0),
        "page_cache_share": max(d_chars - d_block, 0) / d_chars,
        "io_source_hint": ("page_cache" if d_block < 0.05 * d_chars
                           else "block_device" if d_block > 0.95 * d_chars
                           else "mixed"),
    }
