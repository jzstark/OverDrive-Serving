# 帧程序描述 v1

这是搜索侧的内部描述，不改变SDK或运行manifest。五份JSON由适配器源码核对填写；`frame_program.py`读取依赖和效果，生成变换候选及推导记录。生成结果仍由既有完整程序评估器核验。

## 格式

| 字段 | 内容 |
|---|---|
| `scopes` | 有父节点的作用域：deployment→stream→frame→request→question→token |
| `values` | 值的版本有效作用域；`snapshot`表示在生产者本次调用中已物化、后续只读的结果 |
| `states` | 状态作用域、规范别名、后续消费者、per-target重置策略 |
| `stages` | `reads`、`outputs`、`writes`、外部`effects`及其完整性、资源、源码来源、执行作用域 |
| `observable_outputs` | 程序对外输出，构成删除分析的根 |
| `factors` | 工具参数、作用阶段、改变的工作量/形状/精度/资源，以及所需规则决定 |
| `constraints` | `when`条件满足时必须满足`require`，记录适用性或等价消除的原因 |
| `execution_entry` | 已有执行入口；分析器只产生选择，不自动加载模型 |

阶段输出有唯一生产者，循环状态使用显式状态对象。别名先归一化。对物化结果的复用从本次物化之后开始，例如可以在一次请求内复用随机翻转后的视觉编码；这不省略准备时的随机调用。

工具的`contract_target`随组合传播：任一选中工具要求数值资格，整个组合即进入`numeric`核验路径；其余组合保留`exact_target`核验目标。目标不是已取得的资格，完整候选仍需核验。

## 共同规则

- 输出没有消费者或可观察根，且对应计算无副作用：提出删除候选。多输出计算需要明确可独立删除的声明。
- 输入在外层作用域不变，计算无状态写入与外部效果：提出提升或复用候选，依赖版本/执行身份改变时失效。
- 固定初始化具有可执行的重复调用守卫：提出带守卫的一次初始化；tokenizer注册走此规则，不冒充纯函数。
- 状态写入被未来帧消费：保留写入者和它的完整输入生产链。同帧内后续问题消费的状态另标`retain_within_scope`。
- 不通向未来帧效果的输出依赖切片：在整份输出被省略时可一并省略。该决定不允许随意删除仍有当前消费者的中间阶段。
- 因果解码器的实际嵌入前缀、位置、mask与请求内缓存合同吻合：提出带运行时守卫的前缀复用，仍按完整候选数值合同核验。
- 未知副作用、随机数写入及别名冲突：保留阻塞原因和源码位置，供Agent或适配器修订。

## SafeAuto实例

真实描述节选（完整输入见`safeauto.json`）：

```json
{
  "pixels": {"scope": "request", "snapshot": true},
  "vision": {
    "scope": "question",
    "reads": ["pixels", "weights"],
    "writes": [],
    "effects": [],
    "effects_complete": true,
    "outputs": ["features"]
  }
}
```

推导链：pixels在本请求物化，weights在部署期固定→vision无写入/副作用→其结果可在request内复用→像素版本或执行身份变化时失效。另一方面，prepare写Python RNG，因此不能用一个通用结果缓存跳过prepare。

`prefix_kv_reuse.py`的运行时守卫检查展开后的嵌入、默认位置、无padding，并只保留匹配的KV前缀。文本相同不替代嵌入相同。

## 五模型代表决定

| 程序 | 描述推导出的决定 |
|---|---|
| SimLingo | 删除无人消费的完整词表头；保留实际采样头与动作头 |
| SafeAuto | 请求内视觉复用、带守卫的前缀KV、量化元数据提升、拒绝随机处理器通用缓存 |
| MindDrive | 带守卫的token注册初始化、保留时序记忆生产链、显式CPU/GPU影响范围 |
| Impromptu | 无跨帧历史的输出切片、模板与精度同时影响prefill/decode的工作量和单位成本 |
| Alpamayo | 保留摄取与commit及其上游视觉/准备；生成只写本目标重置的scratch/RNG时可省略 |

Alpamayo使用修复后的有效KV区域合同和每目标种子；prefix/tail的逻辑分区来源在描述中列出。MindDrive的历史义务不自动决定摄取频率，频率变化另走相应质量合同。

## 运行

在仓库根目录：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=scripts/streaming python -m unittest test_frame_program -v
```

`run_structure_cpu.py`输出五模型`scope_derivations.json`及源码哈希，同时检查三个新目录和既有40/24/20目录逐项相同。初始分解只读取工具阶段/条件联系；性能关系随后由查询学习。
