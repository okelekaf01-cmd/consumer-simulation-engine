# Consumer Simulation Engine

面向电商选品与商品概念测试的本地消费者模拟引擎。卖家可以用自然语言描述商品，宿主 Agent 按需追问。引擎根据冻结的实验条件独立采样消费者的开放回答，将回答映射到购买意愿等测量维度，并向 Agent 导出逐条数据。如何解释结果、选择商品和撰写报告由宿主 Agent 决定。

**v0.1 已提供本地 CLI。** 卖家在对话里调整人群，Agent 编辑实验文件，引擎展示实际人数、请求样例和预算。方案冻结后，同一面板可以测试多个商品。内置 mock 用固定英文回答验收执行流程，真实推理通过用户自己的 DeepSeek API Key 运行。真实销量盲测仍待进行。

## 跑一次本地实验

使用 Python 3.11 或更新版本，在仓库根目录执行。下面的示例命令适用于 PowerShell。采样和导出只需基础安装。

```powershell
python -m pip install -e .
python -m consumer_sim preview examples/lunchboxes.json --out runs/lunch-01
python -m consumer_sim run runs/lunch-01
python -m consumer_sim status runs/lunch-01
python -m consumer_sim export runs/lunch-01 --out runs/lunch-01/raw-export
```

两款虚构饭盒共享 12 个画像，各独立回答两次，共 48 个槽位。示例三个午餐环境得到 6、3、3 人。每个槽位只有一份独立访谈上下文。已安装的命令 `consumer-sim` 与 `python -m consumer_sim` 等价。

## 调整实验

复制并编辑[饭盒实验](examples/lunchboxes.json)。商品只要求稳定的 `id` 与自由文本 `description`。每个实验共用一个市场、语言、场景和开放问题；一次 API 调用只看到一件商品。v0 接受文字刺激。实验 ID、细分来源、评分锚句和外部真值均留在本地。自由文本里的销量徽章等线索需要在准备商品材料时清除。

| 想调整什么 | 修改位置和行为 |
| --- | --- |
| 人数与配比 | 修改 `population.size` 和各细分的 `percent`，合计 100。每一条组内 `profiles` 是一整组同时成立的属性，等概率抽取。年龄、性别、身份等按本题需要填写，缺省字段保持未知。 |
| 抽样方式 | `quota` 按最大余数取整，`probability` 按比例逐人抽取。默认使用操作系统随机源。可加整数 `seed` 做开发测试。实际面板与哈希保存在运行中。 |
| 重用已有面板 | 将 population 改为 `{"mode":"import","size":12,"source":"panel replay","panel_file":"personas.jsonl","panel_hash":"…"}`，文件路径相对配置文件。用前次导出的 personas.jsonl 和 manifest.panel_hash。 |
| 做对照 | `arms` 可设为 `["persona","no_persona"]`。两组复用商品、场景、槽位和重复数，无画像组移除个体背景。示例总量随之由 48 增至 96。 |
| 并发与预算 | 修改 `execution` 中的 concurrency、rpm、tpm、超时、有限重试、最大输出和 USD 费率／总额。预览按每条消息的 UTF-8 字节加封装余量估算输入上界，按最大输出预留。显示首轮和全部重试的预留额。 |

`preview CONFIG` 只预演。`preview CONFIG --out NEW_DIR` 创建供审阅与执行的同一份快照，返回 run_id 与面板哈希。随机模式再次预演可能抽出不同的人。需要改配比时选新目录，已冻结的运行继续读取 SQLite 中保存的原始消息。

### 真实 API 与续跑

把 `execution.provider` 改为 `deepseek`，填入账号可用模型、当次适用的未命中缓存输入费率、输出费率（USD / 百万 token）、费率依据和正数预算。Key 通过进程环境变量 `DEEPSEEK_API_KEY` 提供。真实数据仅发送到预览显示的固定端点。先核对外发范围和资金授权，再对冻结目录执行 `consumer-sim run DIR --live --progress`。[供应商请求说明](https://api-docs.deepseek.com/api/create-chat-completion/) · [供应商费率](https://api-docs.deepseek.com/quick_start/pricing)

Ctrl+C 首次停止派发，等待在途请求收尾。`resume DIR` 会使用同一快照，真实运行需附 `--live`。SQLite 为每次请求先登记尝试、预留费用，再保存返回。预算不足会停在下一个待派发槽位。超时或崩溃后远端可能已计费，保留原预留，重试另占额度。401/402/403 会暂停派发。达到尝试上限的样本保留终态。账本使用填写的费率和供应商返回的用量；缺失用量保留预留。供应商实际扣费以账单为准。CLI 正常成功返回 0，输入或运行目录错误返回 2，采样未全部成功返回 3。部分结果也可以导出。

## 在本地测量购买意愿

安装评分依赖并下载一次英文编码器。以下使用固定的公开模型修订；评分时从磁盘读入，原话留在本地。ONNX 与 tokenizer 的实际文件哈希会计入评分版本。[模型卡](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9)

```powershell
python -m pip install -e ".[score]"
$modelDir = "models/minilm-en"
$revision = "751bff37182d3f1213fa05d7196b954e230abad9"
$baseUrl = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/$revision"
New-Item -ItemType Directory -Force $modelDir | Out-Null
curl.exe -fL "$baseUrl/tokenizer.json" -o "$modelDir/tokenizer.json"
curl.exe -fL "$baseUrl/onnx/model_quantized.onnx" -o "$modelDir/model_quantized.onnx"
consumer-sim check-scale examples/intent-development.jsonl --model-dir $modelDir
consumer-sim score runs/lunch-01 --model-dir $modelDir
consumer-sim export runs/lunch-01 --out runs/lunch-01/scored-export
```

计算每个开放回答与两套五档购买意愿锚句的余弦相似度，逐组减最小值、归一化，再取组间均值。导出相似度、档位权重、均分及复核原因。重新评分保留原话；评分器版本相同则跳过已有结果。不同锚句可用 `--anchors FILE`，JSON 含 `language`、`dimension_id` 和 `groups`，其中每组按意愿从低到高排列五句。实验语言必须与锚句一致，编码器也需适用于该语言。随附量表针对 English，缺信息与条件句使用有限的英文规则。[方法来源](https://arxiv.org/abs/2510.08338)

**已知测量局限。** 本地英文开发样例中，“原本想买，但已决定放弃”得到约 3.18/5，人工预期区间是 1–2。明确拒绝和明确愿意的得分约为 2.59 和 3.64，存在向中间集中的现象。六条自编样例里有两条落在预期范围或正确弃评。这组例子用于暴露误判，规模和来源都不足以估计准确率。Agent 应同时读取原话和评分状态。

## 导出与销量盲测

每次导出到新目录。`manifest.json` 包含运行 ID、配置、模板、面板哈希、评分规格及数据文件 SHA-256。`responses.jsonl` 覆盖全部计划槽位，`attempts.jsonl` 保存每次请求及原始返回。`scores.jsonl` 内的 response_id 对应同一运行中的采用尝试。通过 `stimuli.jsonl` 和 `personas.jsonl` 联结商品与画像。先看 `summary.json` 的成功、失败、未执行和分版本可评分数，再比较同一画像对不同商品的反应。mock 的回答和用量均为测试夹具。

盲测由 Agent 在揭晓前写出 UTF-8 的 `predictions.csv`（stimulus_id,score），锁定其 SHA-256，并预先记录 k、候选范围、标签窗口与基线。随后在独立评价步骤提供 `truth.csv`（stimulus_id,units_sold），两表商品集合必须一致。

```powershell
consumer-sim evaluate predictions.csv --sha256 <已锁定的摘要> --truth truth.csv --k 10
```

评价输出 Top-k 命中数、Precision@k、Spearman 及两个输入的哈希。Top-k 同分按商品 ID 升序；Spearman 同分用平均秩，常量序列输出 null。哈希校验能识别文件变化，揭盲时序由研究者留档。FastMoss 可提供外部销量标签，v0 的评价入口读取准备好的 CSV。

宿主 Agent 的使用约定见 [SKILL.md](SKILL.md)。设计依据见[产品需求文档](docs/prd.md)和[架构说明](docs/architecture.md)。运行回归检查用 `python -m unittest discover -s tests -v`。目前尚未选定项目许可证。
