# 练习说明：新商户泛化

这是练习用的仓库，代码由 Claude 编写，**不能当作任何正式任务的输入文件**。正式任务的起始项目要另开一个新仓库，由你手写，或者用规定允许的工具生成。

- `main` 分支是起始状态：问题已经存在，评估脚本里还有一块没写完。
- `solution` 分支是参考解答：自己做完一遍之后，再拿来对照。

## 准备（只做一次）

```powershell
cd D:\dawn-input\txn-classifier-skew
.venv\Scripts\python classifier\data\generate.py
.venv\Scripts\python classifier\train.py --name base
```

训练大约 30 秒，生成 `checkpoints\base.pt` 和 `runs\base\`。

## 练习步骤

建议边做边用英文讲出来，当作录制前的彩排。每一步都要说清楚三件事：在哪里操作，做什么，为什么这样做。

### 1. 复现问题（大约 5 分钟）

```powershell
.venv\Scripts\python classifier\evaluate.py
.venv\Scripts\tensorboard --logdir runs
```

- 运行之前，先说出你预计会看到什么。
- 留意这几个现象：
  - TensorBoard 里 `accuracy/val_csv` 是 1.0，评估结果却很差。
  - PDF 的复核率超过 30%。
  - 没见过的商户（unseen）复核率比见过的（seen）高得多。
- 讲清楚 val 为什么会骗人：`generate.py` 里 val 只包含 A 组商户，而这些商户在训练集里都出现过。

### 2. 补完"放贷影响"（大约 8 分钟）

打开 `classifier\evaluate.py`，写完 `living_expense_impact()`：

- 用 `compute_summary.effective_include(category, "outflow", False)` 判断一个类别算不算生活支出。
- 生活支出要算两遍，再换算成月均（除以 `statement_months`）：
  - 第一遍全部用真实标签；
  - 第二遍按路由结果：被自动采用的行用模型标签，被送去复核的行用真实标签（因为有人会改对）。
- 返回 `true_monthly`、`model_monthly` 和 `error_pct`，再加上美元影响最大的几组错误（真实类别 → 模型类别）。
- 要讲清楚的判断：为什么不用准确率。同类内部分错（比如超市错成药店）不影响总数；但把生活支出错判成房贷或转账，会让放贷数字偏低。

### 3. 查原因（大约 10 分钟）

先列出几个候选原因，说明每个原因各用什么证据来区分，然后逐个检查：

| 候选原因 | 怎么查 |
| --- | --- |
| 验证集里没有新商户 | 对比 val 准确率和 dev 上新商户的准确率 |
| CSV 和 PDF 两条路径的输入不一致 | 只看见过的商户：PDF 复核率是不是比 CSV 高？把同一笔交易两种写法的 `model_text` 并排打印出来对比 |
| 对新商户过于自信 | 列出置信度大于等于阈值、但判错的行，按美元影响排序。看看为什么会把 `PORSE IN HOME` 判成房贷 |
| 用同一个阈值处理代价完全不同的错误 | 在美元影响排序里，看哪一类错误最贵 |

### 4. 选修法（大约 5 分钟）

至少比较三种修法，说明各自的代价，再做选择：

| 修法 | 提示 |
| --- | --- |
| 统一两条路径的输入（`classifier\text.py`） | 把各家银行对付款方式的写法统一成同一个标记，去掉卡号、日期、时间、参考号 |
| 训练时随机丢词 | 实际试一下，可能没什么效果，没效果也是有价值的结果 |
| 温度缩放 | 能不能压低那个过于自信的错误？ |
| 直接降低阈值 | 复核率会下降，但自动采用的准确率也会下降 |
| 按代价分设阈值 | 预测成"不计入生活支出"的类别时，要求更高的置信度 |

### 5. 实施和验证（大约 8 分钟）

```powershell
.venv\Scripts\python classifier\train.py --name fixed
.venv\Scripts\python classifier\evaluate.py --checkpoint checkpoints\fixed.pt
```

- 在 TensorBoard 里对比 `base` 和 `fixed` 两次训练。
- 先在 dev 上确认修法有效，最后**只跑一次** test：

```powershell
.venv\Scripts\python classifier\evaluate.py --checkpoint checkpoints\fixed.pt --split test
```

- 打开 `reports\metrics.json`，对照完成标准逐项检查。完成标准写在 `config\classifier.json` 和 README 里。
- 用数字下结论，比如"复核率从 X% 降到 Y%，美元误差从 A% 降到 B%"。

### 6. 补测试（大约 3 分钟）

在 `pipeline\test_classifier.py` 里至少加两个测试：

- 同一笔交易的 CSV 和 PDF 写法，统一以后的付款方式标记相同。
- 预测成"不计入生活支出"的类别、但置信度不够高的行，会被送去人工复核。

```powershell
.venv\Scripts\python -m pytest -q pipeline
```

### 7. 收尾总结（最多 4 分钟）

讲清楚四件事：做了什么，关键决定是什么，用什么验证的，还有哪些局限。局限的例子：名字里完全没有类别线索的新商户，仍然只能交给人工；下一步可以考虑主动学习，或者用复核结果反馈来改进模型。

## 对照答案

```powershell
git diff main solution
```

参考解答的做法：统一两条路径的输入；预测成"不计入生活支出"的类别时，置信度要达到 0.9 才自动采用，生活支出类别仍然用 0.6。

test 集上的结果：

| | PDF 复核率 | PDF 美元误差 | PDF 自动采用的准确率 | CSV 美元误差 | CSV 自动采用的准确率 |
| --- | --- | --- | --- | --- | --- |
| base | 29.7% | 3.2% ❌ | 93.2% ❌ | 4.3% ❌ | 90.3% ❌ |
| 参考解答 | 24.8% | 0.0% | 96.0% | 0.0% | 96.2% |

base 在 dev 上的 PDF 复核率是 35.5%，在 test 上刚好低于 30%。所以只看复核率会误判，必须同时看美元误差和自动采用的准确率。

试过但没用的修法（讲出来也是加分项）：

- 训练时随机丢词：复核率不降反升。
- 温度缩放：在 dev 上选出 T=1.5，但那个最贵的错误（`PORSE IN HOME` 判成房贷，置信度 0.87）还是会被自动采用。
- 直接把阈值降到 0.5：复核率下降了，但自动采用的准确率跌破 95%。

你的数字可能会和这里不同，只要讲得清楚、能用证据支持就行。
