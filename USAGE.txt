RBP motif fusion：可替换RNA序列模型的端到端融合层
================================================

1. 仓库需要的文件

rbp_fusion.py       唯一的模型/训练/预测Python入口。
pretrained_rbp.pt   已训练M1/M2参数、RBP编号、细胞编号、有效性掩码与来源哈希。
verification.json  本机合成输入验证记录，不是下游数据集性能结果。
USAGE.txt          本说明。

代码不依赖原项目的本地Python模块，也不内置E盘路径。
M3的第三方源代码和预训练权重按该模型的许可另行获取，不包含在本包。
尚未上传GitHub；上传前由仓库所有者决定自己的代码和导出权重的许可。

2. M1/M2具体包含什么

M1：163个RBP × 16,384种7-mer的完整偏好图谱，及163个覆盖标志。
这是从现有训练好的M1推断缓存导出的图谱，不是把所有格子称为实验测量值。
下游梯度更新图谱参数；本文件不包含原始“RBP蛋白序列→7-mer偏好”的训练器。

M2：正式UTR版CNN＋Transformer＋RBP-guided attention结合预测网络。
导出自 module2_5utr_3utr_run/best_model.pt，训练数据为471,560条UTR记录。
163个RBP编号、HepG2/K562/HEK293T三个细胞编号与原参数保持一致。
权重支持有效性掩码；这版元数据中163个RBP均有UTR训练记录，没有需屏蔽的空槽。
窗口150 nt、步长25 nt、末窗强制对齐；短序列右侧补PAD。
实际输入必须是已经整理好的UTR；此模块不能自行判断任意RNA中哪一段是UTR/CDS。

核查发现，最近外部RNA模型的旧对比入口仍读取.runtime中的414,536条记录版M2。
本发布包明确采用上面的正式UTR权重，没有修改旧对比入口。
因此不能把本发布包训练结果与旧结果当作只改变融合架构的严格消融。
原权重SHA256、训练文件名等见权重内的provenance，可用inspect查看。

3. 正向与反向

UTR → M1 motif特征 ┐
                   ├→ M1↔M2双向Cross-Attention → 两方向各mean/max池化 ┐
UTR＋细胞 → M2特征 ┘                                                ├→ 拼接 → 回归头
UTR → 可替换M3序列编码器 → Attention pooling ─────────────────────────┘

默认128维下：4份RBP向量＋1份序列向量，共640维进入预测头。
Cross-Attention的Query与Key/Value仅来自M1与M2，不来自M3序列分支。
loss默认更新M1图谱、M2全部参数、M3编码器、融合层和预测头。
“M1/M2已训练”是初始化状态，不代表下游训练时冻结。

Cross-Attention、投影层和下游预测头是新初始化的。
必须有UTR和对应MRL/TE/半衰期/protein score标签，才能训练具体预测任务。
不同目标分别建模；代码不会把MRL、TE和蛋白评分自动换算成彼此。

4. 环境与检查

使用已有PyTorch环境，或在新环境安装：
    python -m pip install torch numpy

HF模型另需transformers：
    python -m pip install transformers

UTR-LM需要它的官方源代码（含Scripts/esm）和本地预训练权重。
本代码不会自动下载模型。--trust-remote-code用于需自定义代码的本地HF权重。

在本包目录：
    python rbp_fusion.py inspect --rbp-weights pretrained_rbp.pt
    python rbp_fusion.py train --help

5. CSV输入与五折训练

输入为已整理好的CSV/TSV（也支持.gz），每行一条UTR及其标签，例如：
    sequence,MRL
    ACGTACGTACGTACGTACGTACGTACGT,3.2

支持多个目标列，如PGK/CAG；训练前应完成重复记录、缺失值、标签定义等整理。
默认随机种子20261125、随机逐序列五折；每折余下数据中10%用于内部验证。
每折独立加载原始预训练M1/M2/M3，不共享上折微调参数。
特征/目标标准化只使用fit部分；按验证RMSE选最佳轮次并早停。
单元测试只用合成序列，不代表任何实验性能。

UTR-LM融合任务示例（将路径、列名和细胞换成实际内容）：
    python rbp_fusion.py train --backend utrlm --checkpoint /models/utrlm_pretrained.pkl --repo /models/UTR-LM --rbp-weights pretrained_rbp.pt --mode fused --cell HEK293T --data curated.csv --sequence-column sequence --target-columns MRL --seed 20261125 --folds 5 --epochs 12 --output runs/utrlm_fused

纯UTR-LM基线：其余参数相同，改为 --mode baseline，并使用不同--output。
基线可以不传--rbp-weights，不会构建M1/M2或Cross-Attention。

3UTRBERT融合任务示例：
    python rbp_fusion.py train --backend hf --checkpoint /models/3UTRBERT_HF_weights --kmer 3 --trust-remote-code --rbp-weights pretrained_rbp.pt --mode fused --cell K562 --data curated.csv --sequence-column seq --target-columns half_life --log-target --folds 5 --epochs 12 --output runs/3utrbert_fused

HEK293T蛋白评分双输出：--target-columns PGK,CAG（列名应换成数据表真实列名）。
单个训练入口处理一份已整理数据；四个任务分别运行，不混合细胞或标签。
默认batch-size=2，全精度；长UTR可调小batch-size及chunk-batch控制显存。
原有对比脚本的AMP/默认batch设置与本通用训练器可能不同，比较时应统一设置。

6. 接入其他M3

Module 3只需满足一个接口：
    class MyEncoder(torch.nn.Module):
        hidden_size = 640
        def forward(self, sequences):
            # 调用已有模型的可微分编码层，而非最终标量预测接口。
            # tokens: [batch, token_or_chunk_count, hidden_size]
            # valid:  [batch, token_or_chunk_count]，bool类型
            return tokens, valid

若只能取得整条序列向量[B,H]，可把它转成[B,1,H]并返回全True掩码。
forward内不能detach、转numpy，或用no_grad，否则M3不会收到下游梯度。
编码器、tokens和valid应处于与融合模型相同的设备。

可将适配类和构造函数直接加入rbp_fusion.py；也可写外部适配文件：
    python rbp_fusion.py train --backend custom --factory my_adapter.py:create_encoder --factory-kwargs "{...}" ...其他训练参数...

也可直接用Python API，不依赖CLI：
    from rbp_fusion import RBPFeatures, RBPFusion
    upstream = RBPFeatures.from_pretrained("pretrained_rbp.pt")
    model = RBPFusion(your_encoder, upstream, outputs=1).to(device)
    model.fit_normalization(train_sequences, cell="K562")
    optimizer = torch.optim.AdamW(model.parameter_groups())
    prediction = model(batch_sequences, cell="K562")
    loss = torch.nn.functional.mse_loss(prediction, labels)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

7. 输出和预测

每折保存fold_N/best.pt及report.json；总目录保存oof.pt和summary.json。
五折OOF指标包括Spearman、MAE、RMSE和R²；双输出另给平均分的consensus。
新训练必须使用新的output目录，避免误复用旧结果。

用某一折的已拟合任务模型预测：
    python rbp_fusion.py predict --task-checkpoint runs/utrlm_fused/fold_1/best.pt --data new.csv --sequence-column sequence --output predictions.csv

这是单折模型预测，不是五折集成；需要集成时分别预测后取均值。
若迁移电脑，可用--checkpoint、--rbp-weights、--repo覆盖训练时记录的资源路径。
权重中包含训练后参数和标准化统计；预测阶段不重新拟合归一化。
