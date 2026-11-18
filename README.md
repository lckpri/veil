# Veil：让金融机构调用外部大模型 API，而不把隐私数据交给 API 厂商

## 能做到什么，做不到什么

模型要处理什么，就必须看到什么，所以"API 什么都看不到还照常干活"是做不到的。Veil 的目标是：

1. 能识别的敏感值（姓名、证件号、卡号、账号、电话、邮箱、密钥、内网地址、公司名、项目代号）不出内网，出去的只有占位符。
2. 带密级标记、或者敏感实体太多的请求，不走外部 API。
3. 每次调用都留下审计记录，可以证明出去的是什么。

**Veil 做不到的：**

- 规则和名单都没覆盖到的名字会漏出去，见下面的评测数字。
- 去掉名字以后，靠上下文仍然能认出是谁。评测里 12 家真实上市公司只隐去名字，API 12 家全部认了出来。
- 按《个人信息保护法》，去标识化以后的数据仍然算个人信息，不等于匿名化。对境内机构来说，Veil 是一项降低风险的技术措施，不能替代数据出境的合规流程。

## 结构

```
客户端（内部应用 / SDK / Claude Code）
   │  ANTHROPIC_BASE_URL=http://网关地址
   ▼
Veil 网关（内网）
   ├ 识别：机构名单 → 带校验位的号码 → 规则 → 本机小模型（补人名、机构名）
   ├ 替换：张伟 → [PERSON_1]，映射只在内存里，每个请求一份
   ├ 泛化（可选）：本机模型把"总部仁怀的酱香白酒企业"这类可识别描述换成笼统说法
   ├ 路由：密级标记、实体超量 → 本机模型直接回答，或拒绝；图片和 PDF 默认拒绝；本机识别出错也拒绝
   ├ 还原：模型回复里的 [PERSON_1] → 张伟（包括流式输出和工具调用参数）
   └ 审计：logs/audit.jsonl，只记类型计数和出网内容的哈希
   ▼
外部 API（只看到占位符）
```

表格分析另有一种模式（`veil/analyze.py`）：API 只看到列名和列类型，由它写 pandas 代码，代码在本地对真实数据执行，结果不回传 API。

## 本机模型

本机模型用的是 Qwen3-8B（GGUF 格式，4 位量化，约 5GB），由 llama.cpp 在网关进程里运行，不联网。模型文件放在 `models/`，从 ModelScope 下载：

```bash
curl -L -o models/Qwen3-8B-Q4_K_M.gguf https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf
```

llama-cpp-python 在这台 Mac 上要用较旧的 SDK 编译（最新的 SDK 和链接器不兼容）：

```bash
SDKROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk \
CMAKE_ARGS="-DGGML_METAL=on -DCMAKE_OSX_SYSROOT=/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk" \
.venv/bin/pip install llama-cpp-python
```

在 `policy.yaml` 里，把 `local_model_path` 留空就只用规则。

## 使用

```bash
cd ~/Desktop/test/veil
.venv/bin/uvicorn veil.server:app --port 8787           # 启动网关
ANTHROPIC_BASE_URL=http://127.0.0.1:8787 <你的应用>       # 客户端只改地址
```

- 上游 API：读取环境变量 `VEIL_UPSTREAM_URL` 和 `VEIL_UPSTREAM_KEY`；没设置的话，读 `~/.claude/settings.json`。
- 策略：`policy.yaml`。机构名单：`dictionary.csv`，每行"文本,类型"，从 CRM 导出。
- 网关访问控制：设置 `VEIL_GATEWAY_KEY` 后，客户端必须带上这个 key。
- `POST /v1/veil/preview`：只看一次请求出网时会是什么样子，不调用上游。给合规人员用。

## 评测

```bash
.venv/bin/python -m pytest -q                       # 20 个单元测试和端到端测试
.venv/bin/python eval/run_eval.py --data holdout2   # 泄漏率、误伤、任务准确率
```

| 数据集 | 说明 |
|---|---|
| `eval/data` | 开发集，52 条，由模板生成 |
| `eval/holdout` | 40 条，由另一个代理在看不到识别代码的情况下编写。我看过它的漏检并据此改了规则，所以已经不算盲测 |
| `eval/holdout2` | 40 条，同样盲写。第一次评测（只用规则时）是盲测；之后用它调过本地模型的提示词 |
| `eval/holdout3` | 40 条，再加 24 条重新识别样本，同样盲写。本地模型版本的盲测成绩以这一组为准 |

合规对照和残余风险见 [docs/compliance.md](docs/compliance.md)。

结果写在 `eval/out/summary_*.md`。
