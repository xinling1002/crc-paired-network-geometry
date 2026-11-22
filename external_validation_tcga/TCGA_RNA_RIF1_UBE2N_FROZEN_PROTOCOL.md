# TCGA配对RNA外部方向验证冻结协议

冻结时间：2026-09-07。在任何TCGA曲率值计算之前冻结。此时已知标签文件和标签计数，但没有查看TCGA RIF1--UBE2N曲率结果。

## 研究问题

在独立TCGA-COAD/READ配对RNA病例中，MSI-H病例的肿瘤减癌旁RIF1--UBE2N曲率变化，是否比MSS病例更负？

这是RNA-only、MSI-H/MSS方向验证，不是本院RNA+蛋白及IHC dMMR/pMMR设计的完全复现。

## 病例和样本

1. 候选病例限于GDC中同时有Primary Tumor和Solid Tissue Normal STAR-Counts RNA文件的TCGA-COAD/READ病例。
2. 预处理使用全部50个配对病例，不读取MSI标签进行基因筛选或标准化。
3. 确认性模型只纳入高置信MSI-H或MSS病例。
4. 每例每种组织只选择一个RNA文件。优先TCGA样本类型01和11、vial A；其后按associated entity barcode和file UUID字典序确定，选择不依赖表达值或曲率。

## MSI标签

标签来自cBioPortal Datahub `coadread_tcga_pan_can_atlas_2018`样本表中的MANTIS和MSIsensor分数。

- MSI-H：MANTIS > 0.6且MSIsensor >= 10；
- MSS：MANTIS < 0.4且MSIsensor < 3；
- 缺失、中间或不一致：排除。

这些标签是计算MSI代理，不称为直接IHC dMMR/pMMR。

## 固定网络和曲率

1. 使用本院主分析完全相同的93节点、640边Reactome MMR二跳无向拓扑。
2. 不根据TCGA数据删边、扩图、重选种子或重建相关网络。
3. 对STAR-Counts使用unstranded raw count。文库大小用每个文件全部ENSG基因计数计算。
4. 对每个网络基因计算`log2(CPM+1)`，然后在全部50对、100个组织内逐基因做与本院相同的稳健z标准化。
5. 节点权为`exp(clip(z,-3,3))`。
6. 使用ORCO表达加权边长、idleness alpha=0和精确Wasserstein-1。
7. 只计算和检验预先指定的RIF1--UBE2N边；不进行确认性640边扫描。

## 主要统计量

每例响应为：

`delta_kappa = kappa_tumor - kappa_normal`。

主要系数为MSI-H相对MSS的调整后差异。预设支持方向为负。

完整模型：截距、MSI-H、早发状态（诊断年龄<50岁）、病理T分期和项目（COAD/READ）。如果某列在最终纳入数据中无变异或导致秩亏，按照预先固定顺序移除无变异列，再报告最终设计矩阵。

推断：

- HC3 95%置信区间；
- 10,000次Freedman--Lane置换；
- 残差在项目与早发状态联合层内置换；
- 报告预设负方向的单侧置换p值，同时报告双侧p值；
- leave-one-patient-out方向稳定性；
- 不做BH或maxT，因为确认性终点只有一条边。

## 成功标准

外部结果只有同时满足下列条件才称为“方向支持”：

1. 调整后MSI-H系数小于0；
2. 单侧置换p<0.05；
3. HC3 95%区间不跨0；
4. leave-one-out方向稳定率至少0.80。

若不满足，结论写为“不支持”或“不确定”，不得改变标签、曲率、协变量或终点。由于MSI-H仅5例，即使方向一致但区间较宽，也只能称作有限的RNA-only支持。

