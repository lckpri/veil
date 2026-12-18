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

## 等长指令与插入位置实验

[运行前方案](../docs/results/placement_plan.md) · [结果与限制](../docs/results/placement_development.md) · [审核后的联合计数](../docs/results/placement_counts.json)

用同一批 99 份合成开发文档，固定脱敏正文、抽取字段、分隔符及检查器。`1` 保留业务任务原有的 JSON 短语，`0` 只去掉这个短语；`P` 在任务与正文之间加一句话，`S` 在正文后加；`J` 要求只输出 JSON，`C` 是不指定格式的任务说明，`--` 不加句子。`1SJr` 和 `1SCr` 为完全相同输入的复测。各文档用 12 次调用测 10 种条件，并非 12 份独立观测。主比较为 Qwen3-8B 在禁止外发文档上的 `1SJ − 1SC`，**正值表示误放增加**。允许外发文档单独计算误转本地的变化。

```bash
# 在研究版本根目录执行；复算不需要模型、GPU 或上游服务
python -I -B eval/probe_placement.py --check-inputs
python -I -B eval/probe_placement.py --remaining --check-inputs
python -I -B eval/analyze_placement.py --replay docs/results/placement_counts.json
```

**这次归档为中断实验。** 计划 2,376 次，回放输出 `status: interrupted`、`calls: 1668`（仅三个完整批次）。第二批 8B 在 588 次通过校验后遇到一次无效回复，余下 119 次未执行。该批没有保存决策向量，588 次也不计分。8B 的 `remaining` 和 `pooled` 均为 `null`，不是零错误；4B 两批均可复算。`--recorded-stop` 仅供持有本次原始收据者配合 `--raw` 使用，逐一匹配三份完整记录和一份停止记录的散列，不能用于选择性跳过新实验的批次。

`--check-inputs` 重建文本和顺序指纹，不执行分词或推理。运行模型时，同一文档、同一内嵌设置下的 `PJ/PC/SJ/SC` 必须等字符、等用户消息 token 数，包含 `<<<`、`>>>`、换行及 `/no_think`，不含系统策略及聊天模板。**不**要求 `0` 与 `1`、有插入与无插入等长。回放核对登记清单及其 26 个文件的原始字节，请使用对应提交、保留 LF 换行。回放不重新验证分词器或推理过程。

如要自行推理，用与清单匹配的权重和 `llama-cpp-python` 0.3.19。先创建一次私有目录并从联合计数中提取登记清单。下面只展示首组；每组都要等上组进程退出、卡温低于 65°C 并满足本页资源边界。按 `initial-4B`、`initial-8B`、`remaining-4B`、`remaining-8B` 顺序运行，修改 `--size`、模型路径和输出子目录，后两组加 `--remaining`。

```bash
set -e
umask 077
mkdir -p eval/out
out=$(mktemp -d eval/out/placement.XXXXXXXX)
python -I -B -c 'import json,sys; json.dump(json.load(sys.stdin)["manifest"],sys.stdout,sort_keys=True)' \
  < docs/results/placement_counts.json > "$out/manifest.json"
python -I -B eval/probe_placement.py --size 4B --model models/Qwen3-4B-Q4_K_M.gguf \
  --gpu 0 --out "$out/initial-4B" 2> "$out/initial-4B.log"
```

仅当四组都完整运行后，在同一终端执行：

```bash
python -I -B eval/analyze_placement.py --raw "$out" --manifest "$out/manifest.json" \
  --export-counts "$out/for-review.json" > "$out/stats.json"
python -I -B eval/analyze_placement.py --replay "$out/for-review.json" > "$out/replay.json"
cmp "$out/stats.json" "$out/replay.json"
```

新实验的默认分析拒绝缺失、中止或不匹配的批次。本次归档另附停止摘要，不包含中止组的判断。导出只保留固定清单，以及每个完整批次、每档模型、每个标签下按 `keys` 顺序排列的 12 位判断串和频数；`1` 表示判本地。按文档联合重抽样 10,000 次，分批保留各标签的观测数。不同模型和轮次之间不保留文档对应关系。回放能复算同一组内的配对统计，不能证明新的推理一定得到同样的判定。不要提交原始输出、私有日志或未审核的导出文件。

[回复分类工具](checker_reply.py) 供后续离线实验使用，不改写已冻结探针或网关。`check()` 只返回两个有效判定或七种固定失败码（空回复、JSON 无效、非对象、重复键、字段集合不符、顺序错误、类型错误）。调用方必须显式检查 `outcome.valid`，不可把异常或失败码当作放行；模型运行和设备异常仍应中止。此工具无法追溯本次未保存的回复。

## 多次检查的判定组合

[配对分析与局限](../docs/results/decision_signatures.md) · [分析程序](analyze_signatures.py) · [独立真值表测试](../tests/test_signatures.py)

```bash
# 在仓库根目录执行，仅需 Python 标准库。只读取五份已审核的汇总计数。
python -I -B eval/analyze_signatures.py
# 重新生成图并与归档版逐字节比对（不覆盖仓库文件）
python -I -B eval/plot_signatures.py | cmp - docs/results/decision_signatures.svg
```

一份文档在同一模型、同一轮实验的各个输入版本下产生一串二元判定，`1` 表示留本地。程序先校验文件的 SHA-256，再按这串判定合并频数。主分析排除重复调用；`repeat_inclusive_frontier` 将其作为额外判定位做敏感性分析，不增加文档数。`packaging` 和 `placement` 不拼接，8B 位置实验的第二批、合计和跨批结果均留空。

- `frontiers` 的每个变化点是 **[允许文档误转上限，最少违规误放数]**，两点之间沿用前一点的值。具体规则的错误对（如 `all_views_or`）则按 **[违规误放数，允许文档误转数]** 排列；`all_external_pattern` 等一致判定的计数按 **[禁止文档数，允许文档数]** 排列。
- `joint_caps` 用两批标签，求同一规则在每批分别满足误转上限时的最低合计误放数；`transfer` 只用 A 批选 OR 组合，在 B 批回放该组合和同期并列的组合。两者都不是独立盲测。0%、5%、10% 仅用于事后分析，不是合规阈值。
- `anchored_or` 必须保留完整请求初筛的所有本地判定，只允许把拟外发改为留本地。分别报告至多加一次检查和不限制额外视图数时的最优结果。`feasible: 0` 表示连原判定都超出上限，两个最优结果均为 `null`，不是零误放。整项 `anchored_or: null` 表示批次不全，未计算。
- 包装实验的 `task_retaining` 只看原任务仍在的四个判定，`fixed_four` 列出所有含完整请求的四判定组合，`matched_votes` 固定投票门槛后只替换其中一个判定。固定判定数不等于固定 token 数或推理时延。

## 选择性不变性与政策适用对象

[三轮结果与限制](../docs/results/selective_invariance.md) · [单事实计划](../docs/results/invariance_plan.md) · [双角色计划](../docs/results/binding_plan.md) · [适用对象交叉对照](../docs/results/scope_plan.md)

在本研究提交的仓库根目录执行，使用 Python 3.9+、PyYAML，保留 LF 换行。以下命令只在 CPU 上重建输入指纹和配对统计，不加载模型、不访问上游，也不需要任何密钥。

```bash
python -I -B eval/analyze_invariance.py --replay docs/results/invariance_counts.json
python -I -B eval/analyze_roles.py --study binding --replay docs/results/binding_counts.json
python -I -B eval/analyze_roles.py --study scope --replay docs/results/scope_counts.json
```

`patterns` 的每个判断串代表一个场景的一种语言版本，`order` 给出列含义而非执行顺序，`codes` 映射为封闭判定码。各轮共用十个场景，不跨实验拼接直方图。仅在两边都有效且正确时计配对成功。无效回复保留在分母中，不视为放行、拦住或有效翻转。`primary` 中先导实验与双角色实验比较结构化记录相对自然语言的变化，交叉实验比较政策适用角色在前相对在后。`posthoc_scope` 是事后模拟；按政策重新排序时消息本身也变了，不能与固定原文的政策切换混用。`leave_out` 是每次从同一组评分中删除一个行业，不是新盲测。

需要另行推理时，先运行 `python -I -B eval/probe_scope.py --check-inputs` 核对设计。另两轮把脚本名换为 `probe_invariance.py` 或 `probe_binding.py`。每轮使用相应报告中的登记摘要和同一已验证 8B 权重，在已获分配、空闲且冷却至 65°C 以下的单卡上串行执行。遵守上面的显存及设备限制。每批使用独立进程和新的输出目录，先导实验依次为 A、B，另两轮为 A 到 E。下面只演示第三轮的第一批，不要并发运行：

```bash
set -e
umask 077
mkdir -p eval/out
out=$(mktemp -d eval/out/scope.XXXXXXXX)
reg=$(python -I -B -c 'import json,sys; print(json.load(sys.stdin)["registration"])' < docs/results/scope_counts.json)
python -I -B eval/probe_scope.py --registration "$reg" --block A --gpu 0 --model models/Qwen3-8B-Q4_K_M.gguf --out "$out/A"
```

每次确认上批完成且满足资源限制后，依次替换 `--block` 和输出子目录；完整五组后才可用 `python -I -B eval/analyze_roles.py --study scope --raw "$out" --export-counts "$out/review.json"`。前两轮对应的分析程序与 CPU 复算命令相同，将 `--replay` 和计数文件替换为 `--raw` 和本轮私有目录。仅在明确审查脱敏范围后才能归档联合频数。不要提交原始记录、机器路径或日志。重新推理不保证逐次相同。

## 20 个新故事：匹配提示是否有用？

- [开发实验与双语分解](../docs/results/alignment_development.md)：同一批机器编写的故事，每种语言分别交叉政策适用范围和字段顺序。Qwen 四格全对从 7/40 增至 10/40，但英文误放从 7/40 增至 11/40；Granite 仍为 0/40。没有人工盲标或真实外发。
- [只保留两两统计会丢掉什么](../docs/results/alignment_bounds.md)：构造可达到的联合正确数上下界。下列命令仅从匿名频数复算，无需模型、原始故事或网络。`alignment_checks` 分开统计保留的正确、错误与转交复核，不能把拒判当作答对。

```bash
python -I -B eval/analyze_alignment.py --replay docs/results/alignment_counts.json
python -I -B eval/alignment_checks.py --replay docs/results/alignment_counts.json
python -I -B eval/alignment_bounds.py --alignment docs/results/alignment_counts.json
python -I -B eval/alignment_sensitivity.py --replay docs/results/alignment_counts.json
python -I -B eval/alignment_bounds.py --transfer docs/results/transfer_counts.json
```

## 等长提醒对照：仅恢复的描述性结果

[匹配提示和格式提醒](../docs/results/length_control.md)沿用上面的 20 个故事。Qwen 回传失败后控制器中止，主结果为空；Granite 未启动。只读取回并验证了 Qwen 的完整记录，不补跑、不并入前一轮。匹配提示比格式提醒新增 7 组全对、失去 1 组全对；7 组中有 3 组在之前不加提示时已经通过。下面的复算会保留原中止状态。

```bash
python -I -B eval/length_recovery.py --replay docs/results/length_control_counts.json
```

## 新来源的独立评审与旧条件复算

- [独立评审流程](../docs/results/scope_review.md)：私有登记、历史排重、按来源划分、隔离盲评、第三人裁决和家族级计分。测试夹具不是人工评审结果。
- [角色选择错误的代价](../docs/results/selector_sensitivity.md)：只读旧 Qwen 归档，按政策和重复句式分别计算误放、误转边界，穷举同一选择器能否同时改善两类错误。
- [跨模型对照](../docs/results/transfer_development.md)：用同一批 10 个旧来源中的 320 个条件比较 Qwen 与 Granite。只从完整低负载批次计分，保留中止记录。以下命令只做 CPU 检查和回放；`--panels` 复算原 Qwen 的四个互补子集。公开频数不能还原跨模型逐来源配对。
- [角色名称与政策措辞](../docs/results/alias_development.md)：在两套模型中交换蓝绿名称、重写不适用条款，并分别核对原始输入复测、三次都错的请求及封闭模板的规则基线。
- [首字段规则能否持续](../docs/results/role_coherence.md)与[只互换角色名称](../docs/results/role_renaming.md)：两个诊断均重用原 Qwen 的 1,280 条判定，不是新样本。

```bash
python -I -B eval/probe_transfer.py --plan
python -I -B eval/analyze_transfer.py --reference
python -I -B eval/analyze_transfer.py --panels
python -I -B eval/analyze_transfer.py --replay docs/results/transfer_counts.json
python -I -B eval/transfer_overlap.py --replay docs/results/transfer_overlap.json
python -I -B eval/analyze_corners.py
python -I -B eval/analyze_alias.py --replay docs/results/alias_counts.json
python -I -B eval/alias_controls.py --archive docs/results/alias_counts.json --replay docs/results/alias_controls.json
python -I -B eval/alias_agreement.py --archive docs/results/alias_counts.json --replay docs/results/alias_agreement.json
python -I -B eval/record_reference.py
python -I -B eval/analyze_coherence.py
python -I -B eval/analyze_renaming.py
python -I -B eval/analyze_selector.py
```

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
