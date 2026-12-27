# Claworks · 客服 Agent 多轮训练与业务验收

训练跨境电商客服 Agent 根据企业系统回执决定下一步。SFT 学习多轮工具调用，GRPO 从同一工单的初始快照并行采样，规则和语义判别共同校验操作与回复。训练工具只改当前轨迹的沙箱状态。仓库不分发企业工单、模型权重或历史训练结果。

## 1　用一笔退款检查链路

在项目根目录执行，Python 3.10+，需要 Jinja2 和 Pydantic 2。基础依赖可通过 `python -m pip install -e .` 安装。离线测试无需 GPU、模型凭证或数据包。

```bash
python -B run_tests.py
python -B scripts/refund_demo.py
```

| 合成情境 | 预期现象 |
| --- | --- |
| refund | 订单已核实，试算放行，写入一笔退款 |
| approval | 只建审批单并告知待审批 |
| bypass | 受限写在执行前被拒，台账没有退款，留下拒绝记录 |
| needless_approval | 直接办理的任务被不必要地提审，验收失败 |
| no_preview、wrong_amount、denied_preview | 漏试算、试算错金额、试算未放行均触发前置条件违规 |
| late_evidence、false_claim | 事后补证和未写却宣称成功均被识别 |

演示使用固定动作和语义标签，实际调用现有工具与评分器。前两条为合规路径，其余七条均应得到零奖励。训练沙箱允许部分错误决策产生模拟写入以便复盘。审批门禁在写入前阻断受限动作。该实现只演示提交审批，不模拟人工批准后恢复执行，也不提供跨进程支付事务。

## 2　工单、示范和在线任务

数据包另行放置在 `data/batches/{sft,rl,eval}`，每个目录有自己的 manifest.json。按清单加载，不能用文件夹里的文件总数代替有效样本数。模型只获得会话可见字段。业务快照供工具读，验收规范与参考答案留在模型上下文之外。

已有脱敏工单可先转换为 RL 任务。输入为 UTF-8 JSONL，每行包含 case_id、customer_id、customer_message、decision_at、snapshots 和 verifier_spec。可选 ticket_id、market、visible_order_id、entities、expected_policy_id 与 outcome_type。每个快照由带时区的 as_of、readonly_tables 和 policies 组成。取决策时刻及之前最新的唯一版本。调用方负责脱敏、快照内容正确及人工验收条件。导入器不会从客服最终回复自动编造历史初态。可执行样例见 tests/test_tasks.py。

```bash
python -m train.import_tickets tickets.jsonl data/imported/rl
python scripts/build_grpo.py --batch data/imported/rl --out data/imported/features --jsonl-only
```

完整数据生成需要 pandas、pyarrow。两阶段必须用相同的 val-every。脚本按工单 ID 稳定切分，以避免同一工单在某一阶段用于训练、另一阶段却用于验证。最终验收另取 eval 池。清单检查覆盖 ID 和快照摘要重复，不覆盖语义近重复或同模板改写。

```bash
python -m train.tasks --root data/batches
python scripts/build_sft.py --out data/sft/v2 --val-every 10
python scripts/build_grpo.py --out data/rl/v2 --val-every 10
python scripts/evaluate_cases.py replay
python scripts/check_risk_cases.py
```

反例检查固定原来的最终回复和语义标签，每次只改变一个动作。对 44 条退款任务分别构造漏试算、试算金额减半、试算返回不允许、写入后才查订单四种变体，再对 16 条提审任务修改关联工单号，共 192 条。只有工具调用未报错、最终回复未改变、指定风险规则命中且奖励为零才通过。该检查验证评分逻辑，不测量模型表现。

在 Linux 训练环境也可用 `bash scripts/build_training_data.sh` 一次完成检查与构建。Windows 上如果用户站点安装的 NumPy 与系统 pandas 不兼容，当前工作区已用 `python -s -B` 验证这组命令。旧 stage5 文件保留，v2 训练入口只读重建后的分区。

### 实验配额与耗时预算

从历史工单中选取 2,740 个交互任务，分为 2,048 个训练任务、192 个过程验证任务、500 个独立评测任务。计划为其中 300 个任务标注完整示范，分别从训练和验证部分选取 272 个和 28 个。SFT 的示范不计入 GRPO 生成量。运行 `python -B scripts/plan_experiment.py` 读取两份训练 YAML 和评测 YAML，按默认配额核算计划。需要 PyYAML，可安装 `python -m pip install -e ".[data]"`。

| 阶段 | 计算方法 | 预算 |
| --- | --- | ---: |
| SFT | 272 ÷ 4 = 68 步，每步 15 秒，检查、验证与导出共 13 分钟 | 30 分钟 |
| GRPO | 2,048 ÷ 8 = 256 步，每步 8 题 × 4 条候选，合计 8,192 条。每步按 90 秒计，含采样、判分和更新 | 6 小时 24 分钟 |
| GRPO 验证与保存 | 0、64、128、192、256 步各验证 192 题，合计 960 次单路执行。每次验证 6 分钟，128、256 步各保存 3 分钟 | 36 分钟 |
| 配对终评 | SFT 和 GRPO 各执行同一份 500 题，每题一次，串行按 9 秒计算 | 2 小时 30 分钟 |

预算按单机 4 张 A100 80GB、独立 Judge 服务估算。GRPO 含验证保存共 7 小时，两阶段训练共 7 小时 30 分钟，计入配对终评共 10 小时。计划工具不读取历史日志。执行时以启动参数、实际分区和完整批次为准，样本上限在分区内生效，不复制样本补齐配额。终评读取完整独立清单，按实际唯一案例数计算正确率。调试数据少于配额时，终评不会套用计划分母。

SFT 写入多轮 messages 与工具定义。读取时恢复参数结构，清理 Parquet 为异构工具补的空字段。RL 行只保存首轮提示与任务指针，无示范轨迹或示范分数。两端采用同一工具注册表、观测投影与关闭 thinking 的配置。模板、工具或数据变更后应重建 v2 数据。

## 3　训练入口

GPU 训练需要 Linux、CUDA、兼容的 PyTorch、Ray、vLLM 和随包 verl。可用 `bash scripts/setup_env.sh` 建立环境。初始模型目录为 `models/original_model/Qwen3-8B`，下载入口为 scripts/download_qwen3_8b.sh。已有环境可用 PYTHON 指定解释器。先预览命令，再执行训练。

```bash
DRY_RUN=1 bash scripts/run_sft_stage.sh
DRY_RUN=1 bash scripts/run_agenticrl_stage.sh
LOGGER=console bash scripts/run_sft_stage.sh
VERIFIER_PROVIDER=vllm VLLM_BASE_URL=http://localhost:8001/v1 VLLM_MODEL=judge LOGGER=console MERGE_HF=1 bash scripts/run_agenticrl_stage.sh
```

最后一条假设专用 Judge 已在本机 8001 端口以 judge 为服务名启动。训练策略由 verl 管理。未指定 VERIFIER_PROVIDER 时，原工厂默认读取 Qwen API 配置，外部判别会传入回复及评分要点。使用本地数据时建议明确设置本地 Judge。VERIFIER_PROVIDER=none 只作接线调试，启发式结果不可当作正式评测。外部判别返回无效 JSON 或字段类型错误会使训练报错，避免同组混入不同口径。默认 logger 还包含 W&B，示例用 console 关闭外部日志。

| 项目 | 默认值与行为 |
| --- | --- |
| SFT | Qwen3-8B，单机 4 卡，FSDP、BF16，学习率 1e-5，全局批量 4，每卡 micro batch 1，1 epoch，最多 12,288 Token，超长报错。启动前检查每条监督掩码有效 |
| 权重接续 | SFT 成功合并后写 models/latest_sft.txt。GRPO 未指定 MODEL 时读该指针，找不到有效导出会停止。显式 MODEL 可选对照权重 |
| GRPO | 单机 4 卡，FSDP、BF16，vLLM TP=1，学习率 1e-6，KL 系数 0.001，序列级重要性权重上限 2.0。每批 8 题，每题 4 条，PPO mini-batch 8 题，每卡 micro batch 1 条，1 epoch。训练温度 1.0，验证贪心解码，每题 1 条 |
| 多轮采样 | 每条最多 12 次生成。首轮提示上限 12,288 Token，累计响应预算 4,096 Token，含工具回填。调整批量与 K 时要满足分布式整除要求 |
| 训练统计 | 只对 split=train 汇总训练回报，记录完整组、同分组、全零组、异常组和规则命中。high_reward_rollout_rate 是高奖励轨迹比例，只用于诊断 |
| 记录位置 | checkpoints/sft、checkpoints/grpo、models、data/rollouts_verl、data/evals、runs/train_logs。训练轨迹含业务快照、完整上下文与判分记录，应按敏感数据管理 |

## 4　执行与判分边界

- [Agent Loop](train/verl_agent_loop_adapter.py) 异步请求生成，单条轨迹逐步执行。外部 Judge 和落盘交给工作线程。检查生成版本、Token、Mask 与 logprob 一致性。生成发生截断时不执行半段动作。完整观测超预算时停止，未形成有效回复的轨迹零分。
- [沙箱](envs/sandbox_state.py) 使用共享只读初态与独立写状态。run、case、rollout 关联一次尝试，tool_call_id 关联调用与回执，group_uid 用于训练分组。相同退款请求键可重放原回执，参数冲突被拒绝。跨调用重试需要复用稳定的业务键。新的模型决策有独立 ID，系统不会自动认定两次相似意图是同一请求。
- [审批条件](agent/task_policy.py) 在受信任的任务条件和订单快照上判断写入权限。模型拿不到隐藏验收清单。即便处于写入受限状态，缺少材料时也可能需要先澄清。只有规定应提审的任务才以建单为目标。
- [验证器](agent/verifier.py) 检查工具回执、实际台账和回复声明。业务结果、政策、证据、效率、沟通的权重依次为 0.45、0.20、0.20、0.10、0.05。[写入校验](agent/write_checks.py) 要求本任务指定的关键查询发生在业务写入之前，试算必须放行且与实际退款匹配。当前规则面向单一业务目标，独立子任务需要各自声明前置条件后再扩展。
- [风险规则](schemas/reward_schema.py) 对越权、重复落账、错误对象、试算不匹配、虚假承诺等严重错误统一归零。单纯漏做必需写入最多 0.75。相对优势仍依赖组内差异，零分组不能提供有效排序信号。
- [独立验收](train/acceptance.py) 每个案例只执行一次，检查必需写入、授权、取证、回复要点与币种，另报应提审建单、不必要提审、被拦截尝试和违规落账。验收与训练复用底层规则，验收结果不依赖加权奖励阈值。

## 5　比较两个实际模型

服务端需要支持原生工具调用与 Qwen 模板，工具名保留点号。可使用 scripts/serve_vllm.sh 启动策略服务。模型名与服务端加载的检查点名一致。以下示例假设两个策略服务和同一 Judge 服务已就绪。每份输出使用新文件名，避免覆盖旧结果。

```bash
python scripts/evaluate_cases.py model --model sft --url http://localhost:8000/v1 --judge-model judge --out runs/sft.json
python scripts/evaluate_cases.py model --model grpo --url http://localhost:8002/v1 --judge-model judge --out runs/grpo.json
python scripts/evaluate_cases.py compare runs/sft.json runs/grpo.json
```

默认 Judge 位于 http://localhost:8001/v1，可用 --judge-url 指定。上述命令只在显式选择 model 模式时访问配置的服务。比较器要求双方都是模型结果、案例齐全且无重复，并核对任务、模板、工具、Judge 名称和采样协议。报告列出改善、退步、两边都对和两边都错的案例数。replay 只回放参考动作并使用配套语义标签，不能用来比较模型能力。
