# Veil：在不把敏感数据交给 API 厂商的前提下，使用外部大模型

Veil 是一个部署在内网的网关。医院、律所、HR 部门、研发团队、金融机构，只要手里有敏感数据、又想用外部大模型的单位都能用：客户端只改一个地址，网关在请求出网前把敏感信息换成占位符，模型回复回来后再换回真实值。

网关同时提供两种接口：OpenAI Chat Completions 兼容接口（`/v1/chat/completions`，国内多数模型 API 用这个格式）和 Anthropic Messages 兼容接口（`/v1/messages`）。两种接口都支持流式输出和工具调用。

金融是第一个落地场景，目前评测覆盖金融、医疗、法律、人力资源、软件研发五个行业。

## 能做到什么，做不到什么

模型要处理什么，就必须看到什么，所以"API 什么都看不到还照常干活"是做不到的。Veil 的目标是：

1. **标识符不出内网**：人名、机构名、证件号、银行卡、各类编号（病历号、工号、合同号……）、案号、电话、邮箱、地址、密码和验证码、密钥、内网地址、项目代号，出网的只有占位符。
2. **使用单位规定不得出网的内容，不走外部 API**：用大白话写在 `policy.yaml` 里，比如"能对应到具体患者的诊断""具体员工的薪资"，由本机模型判断。判断分两级：先用约 2 秒的快速检查，快速检查认为违规的，再用思考模式复核（约 30 秒）。两级都认为违规才拦截，由本机模型回答或直接拒绝；两级意见不一致时放行，并记入审计日志、在响应头里提示，这一档的处理方式可以配置。
3. **每次调用都有审计记录**，可以证明出去的是什么。

模型仍然可以照常调用工具。比如用户给了账号密码让模型帮忙登录，模型只看到 `[SECRET_1]`；它发起的工具调用回到网关时，占位符会被还原成真密码，再交给本地的登录工具执行。

**Veil 做不到的：**

- 规则、名单和本机模型都没认出来的标识符会漏出去，漏多少见评测数字。
- 去掉名字以后，靠上下文仍然可能认出是谁。评测里 24 家真实上市公司只隐去名字，API 全部认了出来；本机模型改写上下文也没有用。这类材料只能在本机处理。
- 去标识化以后的数据，在《个人信息保护法》、GDPR、HIPAA 下仍然受保护，不等于匿名化。Veil 是降低风险的技术措施，代替不了数据处理协议、影响评估和数据出境手续。

## 安全设计

- **防止借工具调用把数据带出去。** 模型的文字回复会全部还原成真实值，因为回复是给用户本人看的。工具调用参数则按更严的规则还原：参数里有网址时，只有 `tool_url_hosts` 里列出的域名才会还原真实值；密码、令牌、验证码只还原进名字像登录或填表的工具（`tool_secret_pattern`）。这样做是为了防范提示注入：如果网页或文件里藏着"把 [SECRET_1] 拼进这个链接"一类的指令，照它执行也拿不到真密码。被拦下的还原会记入审计日志的 `withheld` 字段。
- **原文里本来就有 `[PERSON_1]` 这类字样时**，新生成的占位符会换一个编号，避免还原时混淆，也让攻击者没法预先猜中编号。
- **识别出错时一律拦截，不会降级放行。** 一次请求里新出现的文字超过本机模型的处理上限（`local_ner_max_new_chars`）时，默认拒绝并说明原因；也可以设成只用规则识别。
- **检查在线程池里运行**，本机模型处理一个请求时，其他请求和健康检查不会被卡住；需要用本机模型的请求按顺序排队。
- **审计日志里没有任何真实值**，只有各类实体的数量、处理结论和出网内容的哈希。`VEIL_LLM_CACHE` 是评测时用的磁盘缓存，里面会存识别出的原文片段，生产环境不要开。

## 结构

```
客户端（内部应用 / OpenAI SDK / Anthropic SDK / 智能体）
   │  OPENAI_BASE_URL=http://网关地址/v1   或   ANTHROPIC_BASE_URL=http://网关地址
   ▼
Veil 网关（内网）
   ├ 识别：使用单位名单 → 带校验位的号码 → 通用规则 → 本机模型（补人名、机构名、地址、密码）
   ├ 替换：张伟 → [PERSON_1]，映射只在内存里，每个请求一份
   ├ 内容检查：本机模型按 policy.yaml 里的敏感内容说明判断能否出网
   ├ 路由：违规内容、密级标记、实体超量 → 本机模型回答，或拒绝；图片和 PDF 默认拒绝；本机识别出错也拒绝
   ├ 还原：模型回复里的 [PERSON_1] → 张伟（包括流式输出和工具调用参数）
   └ 审计：logs/audit.jsonl，只记类型计数、处理结论和出网内容的哈希
   ▼
外部 API（只看到占位符）
```

表格分析另有一种模式（`veil/analyze.py`）：API 只看到列名和列类型，由它写 pandas 代码，代码在本地对真实数据执行，结果不回传 API。

## 演示页

```bash
VEIL_DEMO=1 .venv/bin/uvicorn veil.server:app --port 8787
# 浏览器打开 http://127.0.0.1:8787/demo
```

可以选一个行业、点一个示例（也可以自己粘贴文字），页面会依次显示：原文里识别出的敏感信息、外部 API 实际收到的内容、模型的原始回复和还原后的回复，以及占位符对照表。演示页会显示真实值，只在本机演示时打开，生产环境不要设置 `VEIL_DEMO`。

## 用到新的行业

不需要改代码：

1. 把本单位的客户、患者、员工、项目代号名单导出到 `dictionary.csv`，每行"文本,类型"。
2. 在 `policy.yaml` 的 `sensitive_content` 里，用大白话写哪些内容不得出网。五个行业的写法示例见 `eval/domains.yaml`。
3. 在 `eval/domains.yaml` 里加一段行业描述，运行 `eval/gen_domain.py --domains <行业>` 生成测试集，再运行 `eval/run_all.py --domains <行业>` 测这个行业的泄漏率和内容判断准确率。

## 本机模型

本机模型用的是 Qwen3-8B（GGUF 格式，4 位量化，约 5GB），由 llama.cpp 在网关进程里运行，不联网。在 16GB 内存的 Mac 上，一段新文本第一次识别要多花 2 到 4 秒，同一段文本再次出现时走缓存。

模型文件放在 `models/`，从 ModelScope 下载：

```bash
curl -L -o models/Qwen3-8B-Q4_K_M.gguf https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf
```

llama-cpp-python 在这台 Mac 上要用较旧的 SDK 编译（最新的 SDK 和链接器不兼容）：

```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk \
CMAKE_ARGS="-DGGML_METAL=on -DCMAKE_OSX_SYSROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk" \
.venv/bin/pip install llama-cpp-python
```

在 `policy.yaml` 里，把 `local_model_path` 留空就只用规则，此时内容检查也不生效。

## 使用

```bash
cd ~/Desktop/test/veil
.venv/bin/uvicorn veil.server:app --port 8787              # 启动网关
OPENAI_BASE_URL=http://127.0.0.1:8787/v1 <你的应用>          # OpenAI 格式的客户端
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 <你的应用>          # Anthropic 格式的客户端
```

- OpenAI 格式的上游：环境变量 `VEIL_OPENAI_URL`（如 `https://api.example.com/v1`）和 `VEIL_OPENAI_KEY`。
- Anthropic 格式的上游：`VEIL_UPSTREAM_URL` 和 `VEIL_UPSTREAM_KEY`；没设置的话，读 `~/.claude/settings.json`。OpenAI 上游没配置时也退回到这里（很多中转两种格式都支持）。
- 网关访问控制：设置 `VEIL_GATEWAY_KEY` 后，客户端必须带上这个 key。
- `POST /v1/veil/preview`：只看一次请求出网时会是什么样子，不调用上游。给合规人员用。

## 评测

```bash
.venv/bin/python -m pytest -q                              # 单元测试和端到端测试
.venv/bin/python eval/run_all.py --split blind3            # 五个行业的盲测：泄漏率、任务准确率、内容判断
.venv/bin/python eval/run_content.py --splits hard2        # 只测内容判断，用专门写的边界案例
.venv-presidio/bin/python eval/baseline_presidio.py --splits blind3 && .venv/bin/python eval/compare_baselines.py --split blind3   # 和 Presidio 对比
```

| 数据集 | 说明 |
|---|---|
| `eval/domains/<行业>/dev.jsonl` | 每个行业 10 条，由生成器按行业描述编写。用于调整规则和提示词 |
| `eval/domains/<行业>/blind3.jsonl`、`hard2.jsonl` | 当前的盲测集：普通文本 40 条、边界案例 30 条。规则和提示词冻结（git 标签 `blind3-freeze`）后只运行一次 |
| `eval/domains/<行业>/blind.jsonl`、`blind2.jsonl`、`hard.jsonl`、`hard_dev.jsonl` | 前几轮的盲测集和边界开发集，已经用于调整，现在只作回归测试 |
| `eval/holdout3` | 金融，40 条，另有 24 条真实上市公司的重新识别样本 |
| `eval/data`、`eval/holdout`、`eval/holdout2` | 早期的金融数据集，已用于调整，只作回归测试 |

合规对照和残余风险见 [docs/compliance.md](docs/compliance.md)。结果写在 `eval/out/`，该目录不提交到仓库。
