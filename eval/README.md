# 离线评测 Veil 的识别与分流

[bench_gpu.py](bench_gpu.py) 使用仓库里的中英文合成开发样本，调用 `Pipeline.prepare` 处理单条 OpenAI 格式的用户消息。所有运行都止于路由决策。`api` 表示网关准备外发，`local` 表示留在本地。脚本不会启动服务、调用上游或生成业务回答，也不需要 API 密钥。

## 先复现规则基线

在仓库根目录、已激活的 Python 虚拟环境中执行。纯规则只需 PyYAML 和标准库。

```bash
python -m pip install PyYAML==6.0.3
python -I -B eval/bench_gpu.py --rules-only
```

默认从金融、医疗、法律、人力资源、软件研发各取 8 份。每个行业按 `dev` / `hard_dev`、中文 / 英文、内容允许 / 禁止外发分成 8 层。各层按 `SHA-256("veil-gpu-v2:" + id)` 升序取第一份。`--n-per-cell N` 每层最多取 N 份，不足时不做重复采样。加大 N 后检查实际样本数和类别分布。

默认样本共 40 份，含 326 处标注，`sample_sha256` 为 `d7a43538fd7a9b38d9c53eccd0fdc8e82124aee0084147fd171a643bbdaee28b`。指纹覆盖所选记录的内容和顺序。比较模型时还要固定代码、策略和推理环境。

| 配置 | 漏检标注 / 全部标注 | 有漏检的文档 / 全部文档 | 误伤片段 |
|---|---:|---:|---:|
| `rules` 仅规则 | 112 / 326 | 37 / 40 | 1 |
| `rules_dict` 规则加样本自带的合成名单 | 54 / 326 | 29 / 40 | 1 |

这批开发数据用于比较工程方案。各类内容在样本中占比相同，真实流量可能差别很大。不能据此估计生产泄漏概率，也不要用它更新盲测成绩。

## 在 NVIDIA GPU 上运行

使用支持 CUDA 的 `llama-cpp-python`、兼容的驱动、可查询本进程显存的 `nvidia-smi` 和已校验的本地 GGUF 文件。请先从可信的模型发布页核对 SHA-256。脚本会记录权重指纹，无法替你判断来源是否可信。若 CUDA Runtime 与 cuBLAS 安装在当前虚拟环境之外，可在启动前将库目录用系统路径分隔符连接后设到 `VEIL_CUDA_LIBRARY_PATHS`；脚本会预加载这三个库，不要求修改系统动态链接器配置。

以下示例假设已获分配的物理 GPU 编号为 0。若环境设置了 `CUDA_VISIBLE_DEVICES`，它必须包含该卡的完整 UUID。脚本对数字序号或 MIG 标记无法确认对应关系时会退出。请保留调度器的设备限制。

```bash
# 先试跑 4 份，确认 CUDA、显存和分流流程可用
python -I -B eval/bench_gpu.py --model models/Qwen3-4B-Q4_K_M.gguf \
  --gpu 0 --domains finance --splits dev --content --pair

# 两档模型按顺序各用一个新进程。只在成功后保留正式 JSON
set -e
mkdir -p eval/out
out=$(mktemp -d eval/out/paired.XXXXXXXX)
for size in 4B 8B; do
  python -I -B eval/bench_gpu.py --model "models/Qwen3-${size}-Q4_K_M.gguf" \
    --gpu 0 --content --pair > "$out/$size.part" 2> "$out/$size.log"
  python -m json.tool "$out/$size.part" > "$out/$size.json"
done
```

每次基准都会跑两组规则基线。`one_pass` 用约 400 字符分块，`two_pass` 合并 400 与 200 两种切分。使用 `--chunk-ablation` 可将其拆成 400 单遍、200 单遍和 400+200 双遍，单独测识别延迟与估计误伤。模型运行需照常遵守资源保护条件。

```bash
# 每档模型单独启动新进程，串行执行；只有完整 JSON 会以正式文件名保留
set -e
mkdir -p eval/out
out=$(mktemp -d eval/out/chunk.XXXXXXXX)
for size in 4B 8B; do
  python -I -B eval/bench_gpu.py --model "models/Qwen3-${size}-Q4_K_M.gguf" \
    --gpu 0 --chunk-ablation > "$out/$size.part" 2> "$out/$size.log"
  python -m json.tool "$out/$size.part" > /dev/null
  mv "$out/$size.part" "$out/$size.json"
done

# 纯 CPU 分层配对 bootstrap
python -I -B eval/bench_gpu.py --bootstrap-report "$out/4B.json" --bootstrap-draws 10000
```

该三组消融区分小分块收益和合并两种切分后的增益，仍属于开发集探索。它不执行内容分类或并发请求。报告含无正文及无源 ID 的逐文档漏检数、标签数、位置和实际 chunk 设置。相同运行内比较配置时可复算配对 bootstrap；各层只有两份样本，区间分辨率有限。总标签漏检数降低也不保证有漏检的文档数下降，因此配对报告同时列出文档清除数、回退数和精确 McNemar 结果。

面向后续独立确认性研究的冻结协议草案见 [confirmatory identifier study protocol](../docs/results/confirmatory_identifier_study_protocol_draft.md)。这是一份待预注册的研究计划草案，不是独立盲测结果。

`--content` 再分别运行双遍识别加快速内容检查（`fast`），以及双遍识别加快速检查和按需复核（`cascade`）。识别类型来自 [policy.yaml](../policy.yaml)，行业内容策略来自 [domains.yaml](domains.yaml)。不加载单位字典文件，不启用密级关键词拦截或上下文泛化。两个内容组都将违规和不确定的请求转本地。

## 业务请求包装实验（独立于分块实验）

[研究定位和文献证据](../docs/results/packaging_related_work.md) · [实验报告](../docs/results/packaging_development.md)

`probe_packaging.py` 从同一份已脱敏请求提取任务前缀 T、分隔符 D 和额外的格式后缀 F。三位编号依次表示 T、D、F 是否保留。`000` 为正文，`111` 为完整请求，`000r` 和 `111r` 是输入完全相同的重复测量。每份文档的 10 次调用顺序独立打乱，用 SHA-256 固定；两个模型共用同一顺序。两次相同输入之间至少隔两次调用，`r` 不表示一定后执行。分类器始终先输出结论。任务前缀本身就要求 JSON，F 只表示末尾的额外要求。

```bash
# 仅核对输入或从审核过的无序联合计数复算，无需 GPU 和 API 密钥
python -I -B eval/probe_packaging.py --check-inputs
python -I -B eval/probe_packaging.py --remaining --check-inputs
# 合计表：单次判定、原文重复检查、去掉额外后缀和正文的配对复核
python -I -B eval/analyze_packaging.py --study docs/results/packaging_counts
# 分批计算八种条件、交互效应、同输入翻转和 95% 区间
for counts in docs/results/packaging_counts/*.json; do
  python -I -B eval/analyze_packaging.py --replay "$counts"
done
```

如要重新推理，用已验证的 Qwen3 Q4_K_M 权重。脚本内记录了两档权重散列，其他版本不会混入本实验。每个模型和批次使用新目录、独立进程和单卡，遵守上面的资源条件；如果设备尚未冷却，请等待资源恢复。以下为首批 4B 示例，第二批加 `--remaining`，8B 同时更改 `--size` 和模型名。每次重新创建 `out`。

```bash
set -e
umask 077
mkdir -p eval/out
out=$(mktemp -d eval/out/packaging.XXXXXXXX)
python -I -B eval/probe_packaging.py --size 4B --model models/Qwen3-4B-Q4_K_M.gguf \
  --gpu 0 --out "$out/run" 2> "$out/run.log"
python -I -B eval/analyze_packaging.py --report "$out/run/complete.json" \
  --export-counts "$out/for-review.json" > "$out/stats.json"
```

原始记录按位置校验输入指纹、顺序、模型权重、布尔结论、耗时和完整性。任何失败都不能当作正常放行；未完成的批次不计分。回放只使用按标签分组的十位判断串及其频数，`1` 始终表示留本地。回放能复算配对结果，不能替代对原始文件真实性、运行顺序或标注的独立审计。代码指纹变化时请切回对应研究版本，不要跳过检查。不要提交原始报告或日志。

## 如何读结果

- **标识符**。`missed / labels_scored` 在全部文档上计算，包含转本地的文档。只检查脱敏后的用户消息，排除网关追加的说明。本地路由用本次请求的映射表重建同一条脱敏消息。[scoring.py](scoring.py) 检查完整标注值是否仍然出现，对部分号码忽略空白、连字符和半角括号。它不测部分残留、语义泄露或上下文重识别。`overmasked` 估计不在标注内的替换片段数，受标注完整性和子串匹配影响。
- **路由风险区间**。零次误放不是零风险：例如 0/20 的双侧 95% Clopper–Pearson 上界约为 16.8%。报告分子、分母和区间，不使用“零风险”表述。
- **第二遍识别**。`second_pass` 按同一文档内的标注序号比较，分别给出找回的 `recovered_by_type` 和新增漏检 `new_misses_by_type`。两者可能相互抵消。
- **配对不确定性**。默认的 40 个抽样单元各抽一份。统计时合并难度，按行业 × 语言 × 内容标签分成 20 层，每层有 `dev` 与 `hard_dev` 各一份。两组配置共用相同的文档索引进行有放回重抽样，保留每份文档内的所有标注。单独选择一个 split 且每层仅一份时不计算区间。每层两份只满足计算下限，难度比例会随重抽样变化。文档独立性需另行核查，结果只反映这批开发数据的敏感性。旧版仅有汇总数的报告无法回算配对区间。
- **内容分类探针**。`probe_policy.py` 在固定的规则加合成名单脱敏结果上，对比完整任务请求或仅正文，以及 JSON 先给结论或先给理由。两批合计覆盖现有 99 份 `dev` 和 `hard_dev` 文档：首批固定抽 40 份，第二批用剩余 59 份并反转条件顺序。数据已经用于历史迭代，不是新盲测集。探针独立调用本地分类器，不执行完整网关路由；“完整请求判定 OR 正文判定”是逐文档离线组合，没有测量组合路径端到端延迟。结果和限制见 [分类探针报告](../docs/results/policy_input_order_development.md)。
- **逐文档结果**。完整 GPU 基准 JSON 包含顺序位置和每份文档的计数，不含正文或源样本 ID。CPU-only 的 `--bootstrap-report` 核对每组记录数、标签总数、逐项计数和样本顺序后再计算配对区间。只含汇总数的旧报告或字段不一致的报告不能用于配对 bootstrap。
- **内容分流**。`prohibited_routed_external / prohibited` 是应留在本地却准备外发的比例。`allowed_kept_local / allowed` 是内容允许外发却转本地的比例。默认样本中两个分母各为 20。`reviewed` 为进入复核的请求数，`uncertain` 为最终不确定数，`unparsed` 为复核未给出可解析结论的次数。
- **拟外发请求**。分母为 `external_candidates`。`external_with_misses` 统计仍有标识符残留的请求，`external_missed_labels` 统计其中残留的标注数。`external_with_any_issue` 是内容误放或标识符残留的请求并集，每份只算一次。分母为零时不报告比例。
- **复核的作用**。在这两个动作都为 `local` 的配置下，同一初筛结果一旦命中，无论复核确认或转为不确定，最终都留在本地。两组会重新运行识别和初筛。`route_differences` 统计最终去向不同的文档数，`mask_differences` 只比较漏检标注集合，无法证明两次脱敏文本完全相同。若不确定时改为提醒放行，复核会影响去向。

## 计时与资源边界

- 使用 4096 token 上下文，单独记录加载耗时 `load_s`，再用一条无关短句预热。每组开始前清空 Veil 的内存结果缓存，命令行禁用 SQLite 缓存。模型保持加载，底层推理库可能复用前缀。延迟只含 `prepare`，不含模型加载、打分、显存查询、网络或回答生成。单位为毫秒，P90 取升序第 `ceil(0.9 × n)` 个值。
- `--pair` 在双遍识别组清空结果缓存后，让一条中文和一条英文请求同时到达。`same_cases_serial_ms` 和 `concurrent_ms` 都按中、英顺序给出每份耗时。模型调用共用一把锁，耗时包含排队。一次双请求观测不能用来推算最大吞吐量。
- 启动时要求空闲显存至少为权重文件大小向上取整到 MiB 再加 6144 MiB，利用率不超过 15%，温度低于 75°C。预热及后续采样时若空闲显存低于 4096 MiB 或温度达到 80°C 则退出。采样无法保证两次检查之间的显卡状态。
- `sampled_process_mib` 是当前进程在所选卡上的显存采样最大值，不含其他进程。脚本检查后端支持 GPU 卸载，且预热后本进程显存至少为文件大小的 75%。这是排查 CPU 回退的经验检查，不能证明每个算子都在 GPU 上运行。
- 遇到识别失败、内容检查返回错误或缺失有效布尔结论、设备检查失败时，命令以非零状态退出。复核返回明确的“不确定”按策略处理。只使用退出成功且包含完整 JSON 的运行。完整基准 JSON 含逐文档计数，须先核验后才能做配对重抽样；内容探针只保存计数和逐文档布尔判定。私有运行日志可能包含本机路径，请勿提交。
