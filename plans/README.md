# 实现索引

> 本文记录 main 分支的原方案。v3 的训练流程与消融设置见 [分支说明](../README.md)。

idea、plans 与 `src/alpha_cf/` 使用同一协议：

1. [初始化](01_Initialize.md)：直接加载离线比较确定的 50 个精华种子，保持顺序，不重选。
2. [反事实推理](02_Counterfactual_Reasoning.md)：默认 10 个 parent，一半名额从低贡献半池抽样，其余从未选成员随机抽样；LLM 先解释因子，再自定 0–5 个带假设/预测的机制。
3. [机制证据](03_Mechanism_Credit.md)：delta_cf、pool_credit、signal_distance 三项核心证据，另展示覆盖变化和共同样本排序相关度。
4. [机制记忆](04_Mechanism_Memory.md)：每个种子的固定 chain ID 与全部演化历史，保存理解及证据后的修正，下一次反事实推理复用；子代继承，不跨链共享。
5. [直接生成子代](05_Macro_Evolution.md)：LLM 按 mechanism 量级与 factor 复杂度自主生成每 parent 0–5 个子代，同次调用先修正理解，每项包含完整公式、当前证据引用及基于理解的修改/假设描述，无操作类型约束。
6. [父因子替换](07_Pool_Update.md)：简化与改善统一竞争，完整排名等价组保留最简版本后按 S 比较，最多一个子代替换其 parent。

## 默认参数

| 参数 | 默认 | 说明 |
|---|---:|---|
| --rounds | 10 | 演化轮数 |
| --parents | 10 | 默认 10 个 parent，从当前池做一半名额从低贡献半池抽样，其余从未选成员随机抽样 |
| --reasoning-workers | 5 | 仅 LLM 反事实推理并发；证据测量、memory、演化与替换按原顺序执行 |
| --correlation-threshold | 0.8 | 子代与 peers 最大日均绝对 Spearman 的更新硬门槛（不超过该值） |
| --pool-capacity | 50 | 工作池容量，演化中保持不变 |
| --horizon | 20 | 前向收益跨度 |
| --max-nodes / --max-depth / --max-backtrack | 60 / 10 / 100 | 表达式执行边界 |
| --chunk-size | 64 | 评价分块天数 |
| --alpha / --beta / --gamma / --cost-weight | 5 / 800 / 2 / 2 | 原始分量加权，权重固定且不要求和为 1 |
| --temperature | 0.5 | LLM 温度 |
| --n-factors | 20 | 原回测脚本每天最多选取因子数 |
| --llm-timeout | 600 | 首次 SDK timeout（秒）；后续尝试为两倍 |
| --llm-attempts | 5 | 网络重试与响应纠错的最大请求次数 |
| --llm-retry-wait | 5 | 指数退避初始等待秒数，基础上限 60 秒，另加抖动；尊重数值 Retry-After（上限 300 秒） |

pool_credit 门槛固定为 1e-6，严格大于，无新增参数。父代低贡献集合由删除贡献 U(P)-U(P去掉成员) 排名后半池确定；名额为奇数时低贡献部分多一个，最终顺序打乱。
机制数和子代数均没有命令行参数。机制数由 LLM 依复杂度选择，不超过 5；
子代数由 LLM 依 mechanism 数量、规模与 factor 复杂度选择 0–5 个，允许主动不生成。
R 与 U 均为 signed RankIC；delta_cf=|R(cf)|-|R(parent)|，pool_credit=U(替换后)-U(替换前)，正值分别表示个体与组合改善。
U、pool_credit 与快照权重共用完整 Train 的 in-sample OLS，不做内部时间切分。Train 与 Validation/Test 共用 alpha_cf.normalization.zscore；保存 daily_zscore_v1 标记的池使用冻结 Train 权重，不在评估期重拟合。历史未标记快照保留原评估入口。CF 回测通过 --preserve-cuda-visible-devices 保留父进程的显卡隔离，--cuda 使用同一逻辑编号。
初始化校验全部 50 个成员；memory 只作为 LLM context，反事实公式不自动参与替换。
signal_distance 使用完整 Train 上的平均并列秩归一化信号。将信号展平，缺失填中性 0，记为 a、b；q 为有效观测交集数量 / 并集数量。定义 d = 1 − q·|cos(a,b)|，范围 [0,1]：0 表示完整排序等价（含一致的整体反向），1 表示没有相关排序信息或有效观测不重叠。全零信号双方的 cosine 取 1，仅一方全零时取 0；有效观测并集为空时记 null。使用全时段统一方向，不把每天不同的方向翻转视为等价。

等价分组另外要求有效样本掩码完全相同、完整归一化排名与 z-score 组合信号均以绝对容差 1e-6 一致或整体反向一致；不能仅凭 distance 很小就删除保护项或合并公式。近零距离不证明未来或符号代数等价。
每次演化传入该链全部此前历史，首次演化才为空（--no-memory 消融除外）；多样性仍使用 mean_daily_abs_Spearman。
反事实推理、生成同时考虑简化与质量提升；子代必须满足相关性硬门槛与 pool_credit > 1e-6，再统一竞争；等价简化无例外。

## 完成与验证

- [x] 移除反事实推理处置标签、编辑类型枚举及演化操作分类。
- [x] 新增信号距离，允许等价简化、窗口调整及整式经济重写。
- [x] 默认 parent 改为 10，每 parent 由 LLM 自主决定直接生成 0–5 个子代。
- [x] 按 parent 原位替换，失败保留，记录候选判定与演化路径。
- [x] 同步 idea、plans、README 和入口参数。
- [x] 初始化直接加载冻结种子池，移除重选及其消融开关，补充 Train 终端明细。
- 自动化验证：`PYTHONPATH=src:. .venv/bin/python -m unittest discover -s tests -p test_cf_evaluation.py -v`，使用合成指标与模拟接口，不调用 API 或市场数据。

## 实验开关

- `--no-cf-evidence`：保留反事实推理提案，不执行实测。
- `--no-memory`：保留当前证据，不提供历史。
- `--no-pool-selection`：w/o offspring selection，从语法与结构合法且精确去重后的子代中均匀随机抽取一个，不计算未抽中子代的指标，不使用四项评分、相关性/正信用门槛或信号等价分组；仅抽中后检查数值可用性并为后续轮次计算指标，不因表现差拒绝。抽中者不可用或无新子代时保留父代，不重抽。保留反事实证据、记忆和父选择。旧版结果不可混用。
- `--alpha 0` / `--beta 0` / `--gamma 0` / `--cost-weight 0`：分别删除一个评分项，保留录取门槛。
- `--no-pool-credit`：仅保留历史兼容，不用于当前论文消融。

已撤销候选集合 min–max，恢复原始评分与默认权重 5/800/2/2。Python 抽样由 seed 固定。

复用原表达式库、parser、Qlib、统计函数和最终 adaptive combination 回测。
新逻辑集中于 alpha_cf；不引入额外搜索框架、向量库、参数枚举或最终重选阶段。

论文消融实验仅在 CSI300 上进行，七项预测与组合回测指标统一展示；CSI500、CSI1000 用于主实验及补充收益曲线。

`--llm-only` 是独立的最低条件配置：自动开启 `--no-cf-evidence --no-pool-credit --no-memory --no-pool-selection`，另外均匀随机选择父代，不使用删除信用；LLM 的父代 RankIC 设为 null，不提供任何历史评分/录取反馈。仍保留当前公式、AST、算子说明、结构限制与 LLM 自己提出的未测量机制；子代均匀随机替换。初始池和抽中因子的数值可用性检查、OLS 权重及 Validation/Test 报告仍执行，但结果不参与生成或选择。日志标记 `search_policy=llm_only_v1`。这是多组件联合移除的最低条件对照，不用于单独归因某一个组件。


## 当前受控反馈消融

`train_cf.py --ablation NAME` 明确指定四组之一，未指定且没有旧消融开关时默认 Full。
实现：`src/alpha_cf/ablation.py` 构造模型可见反馈，`prompt.py` 组合无修正提示，`trainer.py` 在全轮实测结束后统一转换反馈，再进入原有生成和入池流程。

| NAME | 干预反馈 | 显式理解修正 | 链式记忆 |
|---|---|---|---|
| `no-feedback-revision` | 隐藏 | 关闭 | 保留 |
| `shuffled-feedback` | 同轮随机错配 | 开启 | 保留 |
| `no-memory` | 真实 | 开启 | 关闭 |
| `full` | 真实 | 开启 | 保留 |

四组共同使用初始理解、机制提案和方向预测；真实干预计算、父代选择、子代数量上限、评分与入池、数据切分及评估完全共用。关闭的是显式修正输出，不宣称能禁止模型内部推理。第一组联合移除实测反馈与修正，不能单独归因其中一个组件。旧 CE/MM/OS 五行矩阵与递增四行属于历史实验，结果不能迁入当前表。

随机错配对当前轮有效干预按数值字段的有效性掩码分组；组内用 Sattolo 随机单环置换整组 `delta_ic / delta_pool / distance / coverage_change / common_rank_correlation`，没有干预拿到自己的向量，保留边际及联合分布。预测误差由接收干预自己的预测与错配后的数值重新计算。独立 RNG 使用 `feedback_seed`（默认实验 seed）和轮号，不改变父代选择的随机数流。同掩码只有一项时隐藏全部实测及误差，并记录 `insufficient_compatible_vectors`，不回退到真实反馈。随机错配不保证破坏所有可能的语义相关性，不应称作独立高斯噪声。

真实数值保留在 `mechanism` 审计事件；`feedback_view` 事件保存模型可见反馈、错配来源和退化原因，这些来源标记不传给模型。第一组历史只有初始理解、未实测提案和选择结果；随机组历史只继承错配结果及相应修正；无记忆组关闭完整历史及 `previous_understanding` 两个入口，审计历史仍保存。当前父因子基础指标、当前池公式及既有简化选择结果是共同信息，不隐藏或随机化入池真实评分。

`args.json` 记录预设、展开后的反馈模式/修正/记忆配置和反馈 seed；每轮池文件记录 `ablation`。新预设禁止混用旧消融开关；未指定预设的历史开关保留原行为并标记 `legacy`。消融层不改动 Full 的两个 prompt、实测、生成和入池路径；四组共同使用新 z-score 组合基线。响应格式校验五次仍不合法时记 llm_parent_skipped，保留父代后继续，而非终止整组。

所有新组均在 CSI300、相同 seed 和 20 轮下重新运行；报告最终轮七项 Test 指标 IC、ICIR、RIC、RICIR、AR、MDD、SR，同时检查退出状态、完成轮次、替换决策数、失败和跳过事件。不得按 Test 挑选最佳轮次。相同轮数并不保证相同 token 成本；单 seed 结果只作探索性比较。
