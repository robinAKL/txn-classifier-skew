# 练习说明：新商户泛化

这是练习用的仓库，代码由 Claude 编写，**不能当作任何正式任务的输入文件**。正式任务的起始项目要另开一个新仓库，由你手写，或者用规定允许的工具生成。

- `main` 分支是起始状态：问题已经存在，评估脚本里还有一块没写完。
- `solution` 分支是参考解答：自己做完一遍之后，再拿来对照。

## 重点：做训练和架构层面的决定

领域负责人的提醒有两条：

- 录制要围绕 ML 的诊断和取舍，不要讲放贷政策，也不要讲 PDF 解析。
- 如果修法只是清理 CSV 和 PDF 的写法，或者调一下阈值，严格的审核员可能会判复杂度不够。

所以这道题的主线是：**建立一个能反映新商户情况的验证方法，用它在几种训练和架构方案之间做有证据的选择。** 统一写法和调阈值只当作要超越的基线。

## 准备（只做一次）

```powershell
cd D:\dawn-input\txn-classifier-skew
.venv\Scripts\python classifier\data\generate.py
.venv\Scripts\python classifier\train.py --name base
```

训练大约 8 秒，生成 `checkpoints\base.pt` 和 `runs\base\`。

## 看实验结果的三个地方

| 工具 | 命令 | 看什么 |
| --- | --- | --- |
| 评估报告 | `.venv\Scripts\python classifier\evaluate.py --checkpoint checkpoints\<run>.pt` | 单次运行的详细结果，写入 `reports\<run>_dev.json` |
| 对比表和仪表盘 | `.venv\Scripts\python classifier\compare.py` | 所有评估过的运行并排比较，写入 `reports\compare_dev.md` 和 **`reports\dashboard.html`**（用浏览器打开：绿色达标、红色没达标） |
| TensorBoard | `.venv\Scripts\tensorboard --logdir runs` | 训练曲线：`loss/train_epoch`、`accuracy/val_csv` |

## 练习步骤

建议边做边用英文讲出来，当作录制前的彩排。每一步都要说清楚三件事：在哪里操作，做什么，为什么这样做。

### 1. 复现问题（大约 4 分钟）

```powershell
.venv\Scripts\python classifier\evaluate.py
.venv\Scripts\python classifier\compare.py
```

- 运行之前，先说出你预计会看到什么。
- 在 TensorBoard 里看：`accuracy/val_csv` 是 1.0，评估结果却很差。
- 留意没见过的商户（unseen）和见过的（seen）之间的差距。

### 2. 补完"放贷影响"（大约 6 分钟）

打开 `classifier\evaluate.py`，写完 `living_expense_impact()`：

- 用 `compute_summary.effective_include(category, "outflow", False)` 判断一个类别算不算生活支出。
- 生活支出要算两遍，再换算成月均（除以 `statement_months`）：
  - 第一遍全部用真实标签；
  - 第二遍按路由结果：被自动采用的行用模型标签，被送去复核的行用真实标签（因为有人会改对）。
- 返回 `true_monthly`、`model_monthly`、`error_pct`，另外加两项：
  - `costly_auto_rows`：自动采用、但跨越了生活支出线的行数；
  - 美元影响最大的几组错误。
- 要讲清楚的判断：为什么不用准确率。同类内部分错不影响总数，跨线的错误才影响放贷数字。

### 3. 验证集为什么没报警（大约 3 分钟）

- 打开 `classifier\data\generate.py`，看 val 是怎么切出来的：只包含训练里见过的商户。
- 结论：val 只能说明模型记住了训练商户，不能用来做选择。
- **快速带过即可。** 泄漏审计本身算课堂作业，不是这道题的重点。

### 4. 建一个按商户分组的验证（大约 6 分钟）

写 `classifier\cv.py`（参考解答里有一份）：

- 把 train 和 val 的商户分成 5 折，每折的商户在训练时完全不出现，训练后再给它们打分。
- 每种方案报两组数：
  - 在配置的阈值下：复核率、自动采用的准确率、每 100 行的高代价错误数；
  - **在相同覆盖率下**（每种方案都自动采用同样比例的行，按置信度从高到低取）：准确率、每 100 行的高代价错误数。
- 要讲清楚的判断：为什么要在相同覆盖率下比较。一个方案如果只是把置信度整体压低，在固定阈值下会显得"更安全"，但这只是换了一个阈值，不是真的变好。
- 要讲清楚波动：各折之间的标准差很大，dev 只有 34 个新商户，一个商户就能让结果明显变化。

### 5. 比较几种方案，做出选择（大约 8 分钟）

| 方案 | 属于哪一层 | 参考解答实测（5 折，只看新商户） |
| --- | --- | --- |
| 统一 CSV 和 PDF 的输入 | 输入（基线） | 准确率 37% 升到 38%，几乎没变 |
| 只调阈值 | 决策（基线） | base 模型的阈值从 0.6 调到 0.9，dev 和 test 都没有一个点能全部通过 |
| 按美元代价加权的损失 | 训练目标 | **没效果**（另外的草稿实验）。训练商户都被背下来，损失接近 0，加权也就没有可加的地方 |
| 标签平滑 0.1 | 训练 | 阈值 0.6 时，高代价错误从每 100 行 4.5 降到 1.0，但复核率涨到 84%；**相同覆盖率下反而更差** |
| 只训练 2 轮 | 训练 | 略有帮助，在波动范围内 |
| 3 个模型集成 | 训练 | 略有帮助（另外的草稿实验），训练成本是 3 倍 |
| **金额单独作为一个输入通道** | **架构** | **准确率从 38% 升到 47%**，提升最稳定 |

```powershell
.venv\Scripts\python classifier\cv.py
```

- 要讲清楚为什么金额有用：名字里没有线索的新商户，靠金额也能分开，比如 300 元的付款不会是房贷。
- 也要讲风险：小额付款容易被推成捐款类（参考解答里 CITY FITNESS 和 SKYCITY 被判成捐款）。

### 6. 实施和选工作点（大约 5 分钟）

- 在 `classifier\model.py` 加金额通道：按 log2 分桶，单独一个小嵌入，在输出层之前和文本向量拼起来。
- 同步修改 `predict.py`、`train.py`、`evaluate.py`，把金额传进去。
- 训练：

```powershell
.venv\Scripts\python classifier\train.py --name fixed
.venv\Scripts\python classifier\evaluate.py --checkpoint checkpoints\fixed.pt
.venv\Scripts\python classifier\compare.py
```

- 在 dev 上选阈值。参考解答选的是 0.7：0.6 时自动采用的准确率不够，0.8 时复核率刚好超过 30%。
- 要讲清楚：阈值是在架构改动之后才选的工作点，不是修法本身。base 模型调到任何阈值都通不过。
- 要讲清楚余量：这个工作点的余量很小，0.8 就会超标。

### 7. test 只跑一次（大约 3 分钟）

```powershell
.venv\Scripts\python classifier\evaluate.py --checkpoint checkpoints\fixed.pt --split test
.venv\Scripts\python classifier\compare.py --split test
```

- 打开 `reports\dashboard.html`，对比 base 和 fixed；在 TensorBoard 里对比两次训练的曲线。
- 打开 `reports\compare_test.md`，对照完成标准逐项检查。
- 用数字下结论。

### 8. 补测试（大约 3 分钟）

在 `pipeline\test_classifier.py` 里至少加这几个测试：

- 金额分桶随金额单调递增；
- 有金额通道的模型，不传金额时会报错，传了金额以后，同一个名字配不同金额会得到不同预测；
- 放贷影响的计算（用 3 行手算的例子）。

```powershell
.venv\Scripts\python -m pytest -q pipeline
```

### 9. 收尾总结（最多 4 分钟）

讲清楚四件事：做了什么，关键决定是什么，用什么验证的，还有哪些局限。局限可以讲这些：

- 新商户的准确率仍然只有五到七成，名字和金额都没线索的商户只能交给人工；
- 工作点的余量小；
- 下一步可以把人工复核的结果反馈进训练（主动学习），或者在新商户上做校准。

## 对照答案

```powershell
git diff main solution
```

参考解答（阈值 0.7）的结果：

| | 数据集 | CSV 复核率 | PDF 复核率 | CSV 自动采用准确率 | PDF 自动采用准确率 | CSV 美元误差 | PDF 美元误差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base（阈值 0.6） | test | 14.0% | 27.3% | 89.2% ❌ | 93.1% ❌ | 4.3% ❌ | 3.2% ❌ |
| 参考解答 | dev | 28.2% | 28.7% | 95.8% | 96.1% | 0.22% | 0.14% |
| 参考解答 | test | 17.5% | 17.7% | 95.8% | 95.7% | 0.00% | 0.00% |

新商户的准确率在 test 上从 57–60% 升到 69–71%。

你的数字可能会和这里不同，只要讲得清楚、能用证据支持就行。
