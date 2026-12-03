RBP-MOTIF：HERODesign候选UTR评分
===============================

本文件夹仅保留预测所需文件，共11个文件：4个Python文件、1份依赖、
本说明，以及weights目录内4套完整任务权重和1份权重清单。

流程：全长mRNA按标注提取UTR -> M1/M2双向Cross-Attention，
与CNN+两层Transformer的M3特征融合 -> 回归头 -> 任务分数及排名。
四套权重均包含所有模块及标准化参数，预测无需重新训练或下载其他M3权重。

安装（Python 3.10及以上；GPU版PyTorch按本机CUDA环境安装）：

::

    python -m pip install -r requirements.txt

主运行入口是score_hero.py。Windows PowerShell完整命令示例：

.. code-block:: powershell

    cd "E:\RBP\output\RBP-MOTIF_transformer_release_20261203"

    python score_hero.py `
      --task hek293t_5utr_variable_mrl `
      --input-kind full-mrna `
      --data "E:\RBP\hero_full.csv" `
      --output "E:\RBP\ranked_mrl.csv"

该例预测HEK293T细胞中5′UTR的MRL，自动加载对应的完整训练权重。
将hero_full.csv替换为实际输入文件路径；CSV包含全长sequence和utr5/utr3标注序列列。
ranked_mrl.csv是输出文件。若移动代码文件夹，也需修改cd后的路径。
PowerShell每行末尾的反引号表示续行，反引号后不要添加空格。

全长输入CSV包含candidate_id、sequence（全长）、utr5、utr3（标注UTR序列）：

::

    python score_hero.py --task hek293t_5utr_variable_mrl --input-kind full-mrna --data hero_full.csv --output ranked.csv

5′UTR任务自动取utr5，3′UTR任务自动取utr3；保留原始全长序列和候选ID。
自定义列名可用--sequence-column full_sequence --utr-column five_prime_utr。

若标注是坐标，提供utr5_start/utr5_end或utr3_start/utr3_end，并明确坐标规则：

::

    python score_hero.py --task k562_3utr_half_life --input-kind full-mrna --coordinate-system zero-based-half-open --data hero_coordinates.csv --output ranked.csv

zero-based-half-open表示0起点、终点不包含；one-based-inclusive表示1起点、终点包含。
自定义坐标列用--utr-start-column和--utr-end-column同时指定。不猜测边界。

若sequence列已经是UTR，去掉--input-kind full-mrna即可。
也可通过rbp_predictor.py predict --task-checkpoint weights/<任务名>.pt显式加载权重；
其余--data、--output及输入格式参数相同。

任务名和本次独立测试Spearman（seed=20261125，80/10/10划分，非五折）：

* k562_3utr_half_life：K562 3′UTR -> 半衰期，0.7977，训练长度164 nt。
* hek293t_3utr_protein：HEK293T 3′UTR -> PGK/CAG相对蛋白评分，平均分0.5592，44–2357 nt。
* hek293t_5utr_variable_mrl：HEK293T 5′UTR -> MRL，0.7046，25–100 nt。
* hepg2_5utr_mrl：HepG2 5′UTR -> MRL，0.7842，50 nt。

默认按预测分数降序排列；--top-k 100保留前100条，--rank-by PGK指定蛋白评分目标。
结果包括实际输入UTR、区域、长度、预测值、排名及训练长度范围标记。
这些是各UTR任务的预测分数，尚未联合评价CDS及全长mRNA区域间作用。

score_hero.py是常用入口；rbp_predictor.py定义完整预测器；
rbp_fusion.py提供M1/M2实现；utr_input.py负责标注提取。四个Python文件须放在一起。
