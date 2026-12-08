"""事件 schema（spec §5.4）与规范词表（spec §3.3 / §4.2）。

本模块是长期契约：字段增删、event_type/stage 顶层词条新增都需按 CLAUDE.md 走
`DECISIONS.md` 回报流程，并同步 ``SCHEMA_VERSION``。
"""

#: schema 版本。任何字段语义变更都必须递增，并配 migration 或显式拒绝合并旧 run。
SCHEMA_VERSION = 1

#: parquet 列顺序（spec §5.4 原文顺序，jsonl 行同序写出）。
EVENT_FIELDS = (
    "schema_version",
    "run_id",
    "workload",
    "host_id",
    "proc_role",
    "proc_id",
    "pid",
    "tid",
    "event_seq",
    "clock_domain",
    "device_id",
    "cuda_stream_id",
    "source_stream_id",
    "frame_id",
    "request_id",
    "scene_id",
    "stage",
    "event_type",
    "span_id",
    "parent_span_id",
    "t_start_ns",
    "t_end_ns",
    "payload",
)

#: spec §5.4。列表以 "..." 结尾，扩充新 event_type 需在 docs/schema.md 登记。
EVENT_TYPES = frozenset(
    {
        "frame_lifecycle",
        "stage_lifecycle",
        "span",
        "counter",
        "transfer",
        "object_state",
        "tap_summary",
        "artifact_ref",
        "frame_output_ref",
        "replay_not_ready",
        "scene_reset",
        "clock_sync",
        "events_dropped",
    }
)

#: spec §3.3 frame lifecycle 状态机。
FRAME_STATES = (
    "scheduled",
    "offered",
    "admitted",
    "started",
    "first_output",
    "output_ready",
    "completed",
    "dropped",
    "cancelled",
)

#: spec §4.2 stage_lifecycle 状态。
STAGE_STATES = frozenset(
    {"created", "ready", "queued", "started", "blocked", "completed", "cancelled"}
)

#: spec §4.2 规范 stage 词表。新增顶层词条需回报；`prefix/sub` 形式的细分属实现者裁量。
STAGES = frozenset(
    {
        "replay_io",
        "sensor_ingest",
        "preprocess",
        "vision_encode",
        "project",
        "dataset_pipeline",
        "decision_expert",
        "action_expert",
        "trajectory_head",
        "prefill",
        "decode",
        "action_head",
        "postprocess",
        "retrieval",
        "verify",
        "reprompt",
        "perception",
        "negotiate",
        "comm",
        "plan",
        "control",
        "data_move",
    }
)


#: spec §5.5 memory-hierarchy 层级。新增 tier 需登记。
TIERS = frozenset({"gpu_hbm", "cpu_pinned", "cpu_pageable", "nvme", "shared_fs"})

#: spec §5.5 搬运对象类别。
OBJECT_KINDS = frozenset(
    {"kv", "activation", "weights", "image", "retrieval_index", "other"}
)

#: spec §5.5 搬运原因。
TRANSFER_REASONS = frozenset(
    {"evict", "prefetch", "restore", "spill", "load", "checkpoint", "input", "other"}
)

#: spec §5.5 object_state 状态。
OBJECT_STATES = frozenset({"allocate", "resident", "evict", "free"})

#: spec §5.5：文件读取必须区分口径。无法判定时只能是 ``unknown``——
#: 此时**禁止**把 syscall 时长或进程 I/O 计数称为 NVMe 传输时间/带宽。
IO_SOURCES = frozenset(
    {"page_cache", "block_device", "direct_io", "shared_fs", "unknown"}
)

#: 完成时间的来源。spec §5.5 要求记录但未枚举，此表属实现侧登记（docs/schema.md）。
COMPLETION_SOURCES = frozenset(
    {
        "cuda_event",       # CUDA event pair 异步查询，device 时钟
        "cupti_activity",   # CUPTI activity record（microscope）
        "io_completion",    # I/O 完成回调 / 同步 syscall 返回
        "host_monotonic",   # host span 包住的同步搬运
    }
)

#: 计时口径。host span 只表示 API/launch 边界，不作为 GPU 执行时间（spec §4.4）。
CLOCK_KINDS = frozenset({"host", "cuda"})


def _validate_in(value, allowed, what):
    if value not in allowed:
        raise ValueError(
            "%s=%r 不在 spec §5.5 词表内（允许 %s）；新增需登记 docs/schema.md"
            % (what, value, sorted(allowed))
        )
    return value


def validate_stage(stage):
    """校验 stage 名取自规范词表，允许 ``decode/lang`` 形式的子级细分。"""
    if stage is None:
        return None
    top = stage.split("/", 1)[0]
    if top not in STAGES:
        raise ValueError(
            "stage %r 不在 spec §4.2 词表内（顶层词条为 %r）；新增顶层词条需回报"
            % (stage, top)
        )
    return stage


def validate_event_type(event_type):
    if event_type not in EVENT_TYPES:
        raise ValueError(
            "event_type %r 未登记；新增需写入 docs/schema.md" % (event_type,)
        )
    return event_type
