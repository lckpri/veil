# Veil

**面向中英文场景的大模型隐私网关**：在请求发往外部 LLM API 之前，于内网自动识别并可逆脱敏敏感信息、按自然语言策略拦截不得出网的内容，并在响应（含流式与工具调用）返回时安全还原。

[![Tests](https://github.com/lckpri/veil/actions/workflows/test.yml/badge.svg)](https://github.com/lckpri/veil/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **离线效果演示**：下载后双击打开 [`docs/demo.html`](docs/demo.html)（无需联网或启动服务，包含 5 个行业真实运行记录与防提示注入演示）。开启 GitHub Pages 后也可在线浏览。

---

## 核心数据（5 个行业盲测，`blind3`）

评测覆盖金融、医疗、法律、人力资源、软件研发共 200 份中英文业务文本、1,365 处敏感信息（规则与提示词在评测前冻结，见 git tag `blind3-freeze`）。同一批数据上与开源方案 **Microsoft Presidio** 实测对比：

| 指标 | Presidio（默认英文） | Presidio（+中文模型） | Veil（仅规则） | Veil（规则+名单） | **Veil（规则+名单+本机 8B）** |
|---|---|---|---|---|---|
| **总泄漏率**（越低越好） | 39% | 36% | 41% | 25% | **6%** |
| 其中：中文文本 | 60% | 53% | 36% | 24% | **5%** |
| 其中：英文文本 | 21% | 21% | 45% | 26% | **8%** |
| 其中：身份证 / 银行卡 / IBAN / USCC / SSN | 38% | 52% | 0% | 0% | **0%** |
| 其中：电话 / 邮箱 | 10% | 17% | 0% | 0% | **0%** |
| 其中：人名（含昵称、称呼、聊天账号） | 44% | 35% | 69% | 40% | **7%** |
| 误伤（不敏感却被替换的片段，200 份合计） | 665 | 825 | 32 | 30 | **89** |
| **任务准确率**（脱敏前 → 脱敏后） | — | — | — | — | **94% → 94%** |

**按自然语言策略拦截不得出网的内容**（两级检查：约 2 秒快速初筛 + 思考模式复核）：
- 普通文本（200 条）：`sensitive_uncertain: local`（默认，从严）时应拦 **100%** 拦住、5%–8% 正常请求转本机模型回答；`warn` 时应拦 **91%**、误拦 **1%–3%**。
- 边界案例（146 条，汇总统计 vs 个人薪资、已公告 vs 未公告等）：`local` 时应拦 **95%**、26%–28% 转本机；`warn` 时应拦 **83%–85%**、误拦 **13%–14%**。

完整评测报告与标注核查见 [`docs/results/`](docs/results/)。

---

## 为什么做 Veil

- **双协议即插即用**：同时兼容 OpenAI Chat Completions（`/v1/chat/completions`）与 Anthropic Messages（`/v1/messages`），支持流式 SSE 与工具调用（`tool_calls` / `tool_use`）。客户端只需改一个 `BASE_URL`。
- **中文与混合语境优化**：覆盖身份证 / 银行卡 / IBAN / 统一社会信用代码校验位、带标签的各类编号（病历号、工号、合同号、MRN）、法院案号与公文文号、街道地址、昵称/称呼共指（`张建华` / `建华` / `张总` 共用同一占位符），并用本机小模型兜底。
- **自然语言内容策略**：用大白话在 `policy.yaml` 里写“哪些内容不能出网”（如“能对应到具体患者的诊断”“未修复的安全漏洞细节”），由本机模型两级判断并路由至本机模型或拦截。开箱提供 5 个行业策略模板（[`examples/policies/`](examples/policies/)）。
- **防提示注入借工具调用外泄**：文字回复全部还原给用户看；工具调用参数若包含非白名单域名的 URL，占位符不还原；密码/令牌/验证码只还原进登录/填表类工具；原文里已出现的 `[SECRET_1]` 等编号会被避开，攻击者无法猜中。详见 [`SECURITY.md`](SECURITY.md)。
- **表格“数据不动，代码出去”模式**（`veil/analyze.py`）：API 只看列名和列类型并生成 pandas 代码，代码在本地对真实数据执行，结果不回传。
- **审计留痕**：每次调用写一行 JSON 到 `logs/audit.jsonl`，只记实体类型计数、路由结论与出网内容 SHA-256，不落盘任何真实值。

---

## 架构

```text
客户端（OpenAI SDK / Anthropic SDK / Claude Code / 内部应用 / Agent）
   │  OPENAI_BASE_URL=http://127.0.0.1:8787/v1   或   ANTHROPIC_BASE_URL=http://127.0.0.1:8787
   ▼
Veil 网关（内网 / 本机）
   ├ 识别：自有字典 → 带校验位号码 → 通用规则 → 本机 GGUF 模型（可选）
   ├ 替换：张伟 → [PERSON_1]，映射仅存内存，单请求独立
   ├ 内容检查：按 policy.yaml 自然语言策略做两级判断（快速初筛 → 思考复核）
   ├ 路由：违规内容 / 密级标记 / 实体超量 → 本机模型回答或拒绝；图片/PDF 默认拒绝；识别出错即拒绝
   ├ 安全还原：文本回复全量还原；工具参数按 URL 白名单与密码工具白名单还原（支持流式）
   └ 审计：logs/audit.jsonl（仅计数与出网内容哈希，无明文）
   ▼
外部 LLM API（只看到占位符）
```

---

## 快速开始

### 1. 安装（纯规则模式，无需编译）

```bash
git clone https://github.com/lckpri/veil.git
cd veil
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置上游 API 并启动

外部模型默认使用 `gpt-6.3-astra`，请确认你的上游支持这个模型 ID 和所用接口。请求中的 `model` 或评测脚本的 `--model` 优先。未指定时可用 `VEIL_MODEL` 覆盖默认值，OpenAI 兼容接口还可单独设置 `VEIL_OPENAI_MODEL`。内网识别和本地回答仍使用 `policy.yaml` 指定的本地模型。

评测、样本生成和表格分析优先使用 `VEIL_OPENAI_URL` 和 `VEIL_OPENAI_KEY`（Chat Completions）。如果仅配置了 `VEIL_UPSTREAM_URL` 和 `VEIL_UPSTREAM_KEY`，则使用 Messages 接口。网关仍按客户端请求的协议转发。仓库内的历史评测结果未使用新默认模型重测。

参考 `.env.example` 设置环境变量。Veil 不会自动加载 `.env`。请将以下示例地址换成可信的 HTTPS 上游，并通过本机环境注入 `VEIL_OPENAI_KEY`。不要把真实密钥写入示例文件。

```bash
export VEIL_OPENAI_URL=https://api.example.com/v1
export VEIL_MODEL=gpt-6.3-astra

# 可选：启用网关鉴权
# export VEIL_GATEWAY_KEY=my-secret

uvicorn veil.server:app --port 8787
```

客户端只需把接口地址指向网关：

```bash
# OpenAI 兼容客户端
OPENAI_BASE_URL=http://127.0.0.1:8787/v1 <你的应用>

# Anthropic 客户端
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 <你的应用>
```

> 仅想查看某条请求脱敏后长什么样、不发往上游，可调用 `POST /v1/veil/preview`（OpenAI 格式加 `?format=openai`）。

### 3. 启用本机小模型（可选，显著降低人名/机构泄漏并开启内容检查）

本机模式使用 `llama-cpp-python` 在网关进程内加载量化后的 GGUF 模型（如 Qwen3-8B-Q4_K_M，约 5GB，完全不联网）：

```bash
# macOS Apple Silicon (Metal)
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python

# 下载模型放到 models/（国内可用 ModelScope，海外可用 Hugging Face）
mkdir -p models
curl -L -o models/Qwen3-8B-Q4_K_M.gguf \
  https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf
```

在 `policy.yaml` 中设置 `local_model_path: models/Qwen3-8B-Q4_K_M.gguf`（留空则自动退回纯规则模式）。套用行业内容策略示例：

```bash
VEIL_POLICY=examples/policies/healthcare.yaml uvicorn veil.server:app --port 8787
```

### 4. 启动本地交互演示页（仅限本机演示）

```bash
VEIL_DEMO=1 uvicorn veil.server:app --port 8787
# 浏览器打开 http://127.0.0.1:8787/demo
```

> 演示页会展示明文与对照表，**切勿在生产环境设置 `VEIL_DEMO=1`**。

---

## 评测与测试

```bash
pytest -q                                        # 离线单元测试与端到端测试（不需模型与 API Key）
python -I eval/bench_gpu.py --rules-only          # 40 份合成开发样本，不需要 GPU 或上游 API
python eval/run_all.py --split blind3            # 5 行业盲测：泄漏率、任务准确率、内容判断
python eval/run_content.py --splits hard2        # 边界案例内容判断评测
python eval/bench.py --n 12                      # 本机延迟基准测试
```

GPU 离线评测的抽样、计分口径和资源边界见 [复现说明](eval/README.md)。以下研究均使用已有合成开发数据，没有向上游发送请求，不能替代独立盲测：

- [GPU 识别基准](docs/results/gpu_development_benchmark.md)：比较 400、200 字符单遍与双遍识别的文档残留和耗时。
- [分类器输入与输出顺序](docs/results/policy_input_order_development.md)：区分违规误放和正常请求误转本地。
- [业务请求包装实验](docs/results/packaging_development.md)：固定分类器，分别改变任务前缀、分隔符和格式后缀，并复测相同输入。参见[相关工作与研究边界](docs/results/packaging_related_work.md)。
- [等长指令与插入位置实验](docs/results/placement_development.md)：对比 JSON 要求与等字符、等用户消息 token 数的普通任务说明。4B 两批均完成；8B 第二批因回复校验失败而中止，未报告 8B 合并成绩。
- [多次检查能纠正多少误放？](docs/results/decision_signatures.md)：用两轮已归档的判断，计算只看二元结论时的样本内下限，并检验首批选出的组合能否在第二批维持误转上限。
- [选择性不变性与政策适用对象](docs/results/selective_invariance.md)：用双语合成场景分别改变排版、草稿和终稿的用途或接收方，以及政策约束的对象。区分按已知政策排序的收益与模型独立理解政策的能力。

如需复现与 Presidio 的对比，请在独立虚拟环境中安装 `presidio-analyzer` 及 `en_core_web_sm` / `zh_core_web_sm` 后运行 `eval/baseline_presidio.py` 与 `eval/compare_baselines.py`。

### 评测数据集说明

| 路径 | 说明 |
|---|---|
| `eval/domains/<行业>/blind3.jsonl`、`hard2.jsonl` | 历史盲测集（每行业 40 条普通文本 + 约 30 条边界案例）。已用于标注核查及回归，不作为新方法的独立验证集。 |
| `eval/holdout3/` | 金融盲测集（40 条）+ 24 条真实上市公司上下文重识别测试 |
| `eval/domains/*/{dev,blind,blind2,hard_dev,hard}.jsonl`、`eval/{data,holdout,holdout2}/` | 开发与历史迭代数据集，保留供回归测试 |

---

## 已知局限与免责声明

- **不是零泄漏**：盲测下仍有约 6% 的敏感信息会漏出（主要是不带标签的内部编号和聊天昵称）。Veil 是降低风险的去标识化技术措施，不能替代数据分级、委托处理协议（DPA/BAA）与合规影响评估。
- **无法防上下文重识别**：24 家真实上市公司仅隐去名称时，外部模型 24/24 全部认出；用本地 8B 模型改写描述亦无效（24/24，且任务准确率下降）。涉及特定主体且上下文高度可识别的材料，应通过 `sensitive_content` 或 `local_only_markers` 留在本地。
- **单机吞吐有限**：在 16GB Apple Silicon 笔记本上，未命中缓存的新文本单次本地识别约 10 秒、需复核时约 36 秒，适合个人/小团队试用与演示；高并发生产部署需将本地识别/复核迁移至 GPU 推理服务（如 vLLM）。
- **合规参考**：[`docs/compliance.md`](docs/compliance.md) 整理了中国《个人信息保护法》《数据安全法》、金融行业标准及 GDPR/HIPAA 等的对照草稿，仅供参考，**不构成法律意见**。

---

## License

[MIT](LICENSE)
