# 数据来源与处理说明

## 数据来源

公开贷款违约预测赛题数据（阿里云天池「金融风控-贷款违约预测」同源结构）。字段为 `id, loanAmnt, term, interestRate, installment, grade, subGrade, employmentTitle, employmentLength, homeOwnership, annualIncome, verificationStatus, issueDate, isDefault, purpose, postCode, regionCode, dti, delinquency_2years, ficoRangeLow, ficoRangeHigh, openAcc, pubRec, pubRecBankruptcies, revolBal, revolUtil, totalAcc, initialListStatus, applicationType, earliesCreditLine, title, policyCode, n0–n14`，共 47 列；目标变量 `isDefault`。数据为**脱敏后的信贷记录**，`employmentTitle`、`postCode`、`title` 等字段已做匿名化处理，不含真实姓名、证件号或联系方式。

## 随仓库附带的数据文件

| 文件 | 规模 | 大小 |
|---|---|---|
| `data/sample/train_sample_200k.csv` | 200000 行 × 47 列 | 41.7 MB |
| `data/sample/train_preview_200.csv` | 200 行 × 47 列 | 42 KB |
| `data/sample/sample_submit.csv` | 提交格式样例 | 2.1 MB |

## 字段字典

| 字段 | 含义 | 类型 |
|---|---|---|
| `id` | 记录唯一标识 | 整数 |
| `loanAmnt` | 贷款金额 | 数值 |
| `term` | 贷款期限（3/5 年） | 类别 |
| `interestRate` | 贷款利率 | 数值 |
| `installment` | 分期金额 | 数值 |
| `grade` / `subGrade` | 信用评级 / 子评级 | 类别 |
| `employmentTitle` | 职业名称（已匿名化） | 类别 |
| `employmentLength` | 工作年限 | 类别 |
| `homeOwnership` | 房屋所有权 | 类别 |
| `annualIncome` | 年收入 | 数值 |
| `verificationStatus` | 收入核实状态 | 类别 |
| `issueDate` | 贷款发放日期 | 日期 |
| `isDefault` | **目标**：是否违约 | 0/1 |
| `purpose` | 贷款用途 | 类别 |
| `postCode` / `regionCode` | 邮编 / 地区代码（已匿名化） | 类别 |
| `dti` | 债务收入比 | 数值 |
| `delinquency_2years` | 近 2 年逾期次数 | 数值 |
| `ficoRangeLow` / `ficoRangeHigh` | FICO 评分区间 | 数值 |
| `openAcc` / `pubRec` / `pubRecBankruptcies` | 账户数 / 公共记录 / 破产记录 | 数值 |
| `revolBal` / `revolUtil` | 循环信贷余额 / 使用率 | 数值 |
| `totalAcc` | 信用账户总数 | 数值 |
| `initialListStatus` / `applicationType` | 初始列表状态 / 申请类型 | 类别 |
| `earliesCreditLine` | 最早信用记录时间 | 日期 |
| `title` | 贷款标题（已匿名化） | 类别 |
| `policyCode` | 策略代码 | 类别 |
| `n0`–`n14` | 匿名化特征列 | 数值 |

## 处理方式

字段画像与缺失统计 → 目标分布与不平衡检查 → 评级 / 利率 / 期限分组分析 → 数值特征相关性 → 特征工程与编码 → 训练验证划分 → 模型训练与评估（AUC / KS）→ SHAP 全局与局部解释 → 阈值-收益曲线与 ROC-KS → 生成提交文件与 HTML 报告。

## 使用注意事项

- 原始全量 `train.csv`（80 万行，167MB）与 `testA.csv` 超出 GitHub 单文件上限，**未随仓库分发**；需要全量数据请到天池对应赛题页下载。
- 仓库内的 20 万行子集用固定随机种子抽取，字段与原表一致，统计结论与全量会有差异，仅供流程练习。
- 数据本身为赛题方脱敏后的公开数据，但仍属信贷场景，**仅供学习与练习，不得商用**。

## 隐私与合规

- 仓库内只有源代码、文档、聚合统计结果与已脱敏/合成的练习数据；不含原始明细、密钥、身份信息或临时缓存。
- 整理时已移除源文件中的姓名、学号、本机绝对路径等标识；所有路径改为项目内相对路径。
- 使用课程 / 竞赛 / 第三方数据时，请先向提供方取得授权并遵守其许可与引用要求。
- 若自备数据含用户生成内容（评论、账号、联系方式），请自行完成脱敏后再运行。
