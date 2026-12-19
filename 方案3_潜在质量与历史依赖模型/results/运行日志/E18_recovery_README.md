# E18：冻结 E12 的独立连续模拟参数恢复

使用 E17 原模型代码与 E16 细网格全样本估计作为情景 A 生成参数。情景 B 仅替换三个质量增量位置参数为 -0.9/-1.2/-0.7。模拟器使用连续质量、不通过估计器的离散转移矩阵生成数据。每份模拟复用原始比赛人数结构（2000场/13917行），不复用原始行动或冠军。所有16个参数自由估计，固定两个常规初始值；前两份/情景额外添加近零起点。按收敛起点最低训练联合NLL选取，不以真值选解。固定0.25网格、CPU两线程、FP64。原始工作簿SHA256已校验，0.125网格原E16损失重算一致。

复现（Python，numpy/pandas/scipy/torch/openpyxl）：
```
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python recover.py --data /path/to/原始数据.zip --scenario data_like --seeds 101 202
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python recover.py --data /path/to/原始数据.zip --scenario data_like --seeds 303 404 505 606
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python recover.py --data /path/to/原始数据.zip --scenario weak_gain --seeds 711 822
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python recover.py --data /path/to/原始数据.zip --scenario weak_gain --seeds 933 1044
```

out/：十份完整结果JSON，含真值、各起点参数、损失、迭代、计时、边界及概率检查。summary.json：汇总。run_*.log：实际四批日志。总程序内计时55.788秒（含四次读数据，不含导入），优化累计45.943秒。24次均报告收敛。两常规起点的损失最大差1.90e-11/场。额外近零起点均给出更差的结果。

结论：E16附近情景的质量增量和历史项总体可恢复，但精进增量、第二阶段精进选择斜率存在较大误差；低增量情景恢复明显不稳，1份最佳解两增量位置参数触下界。不能以6/4次有限模拟证明全局识别、覆盖率、无偏性或真实数据中的因果解释。尚无独立最终测试、聚类稳健推断或零增量边界检验。原始数据不随包分发。
