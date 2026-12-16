# 基于二维数据分布的 DDPM 与 DDIM采样性能对比研究

## 复现CPU预实验

在本目录运行以下命令。已验证环境为 Python 3.9.13、NumPy 1.21.5、SciPy 1.9.1、Matplotlib 3.5.2、scikit-learn 1.0.2 和 threadpoolctl 2.2.0。脚本把 BLAS 线程数限制为 1。

```powershell
python experiment.py --iterations 500 --beta-max 0.999 --output results
python experiment.py --iterations 4000 --beta-max 0.3 --output calibration
```

## 实验设置

- 通过 scikit-learn 的 make_moons 生成 5000 个训练样本，噪声标准差为 0.06。使用独立随机种子生成参考样本，并用训练集的均值和标准差统一变换数据。
- 训练一个 9666参数的 MLP 预测噪声。训练批量为 256，Adam 学习率为 0.001。每次运行的六组采样共享一套权重。
- DDPM 使用相邻时间步与后验方差。DDIM 取 eta=0，从 100 到 1 均匀选取指定数量的整数时间点，再更新到 0。
- 每个种子在六组之间共享相同的高斯初值。每组每种子生成 512 个样本。采样预热后，以打乱的组顺序计时。计时覆盖反向循环及其内部噪声生成。
- 指标为带偏 RBF MMD²，核带宽为训练集中前 1000 个标准化样本两两欧氏距离的中位数。图表的误差棒为 3 个采样种子的样本标准差。散点图标出固定显示范围之外的点数，MMD² 仍包含全部样本。

## 结果文件

`run.json` 记录环境、终止步信噪比和训练耗时。`metrics.csv` 和 `summary.csv` 分别保存逐次和汇总结果。`loss.csv` 保存训练损失，`weights.npz` 保存模型权重、扩散日程及标准化参数，`samples.npz` 保存生成和参考数据。

`results` 对应跑通流程的首轮结果。`calibration` 同时调整了训练轮数和 beta 上限，图中质量变化不能归因于单一调整。两批结果均属于预实验。

## 方法来源

- Ho、Jain 与 Abbeel，Denoising Diffusion Probabilistic Models，2020。<https://arxiv.org/abs/2006.11239>
- Song、Meng 与 Ermon，Denoising Diffusion Implicit Models，2021。<https://arxiv.org/abs/2010.02502>
- Nichol 与 Dhariwal，Improved Denoising Diffusion Probabilistic Models，2021。<https://proceedings.mlr.press/v139/nichol21a.html>
