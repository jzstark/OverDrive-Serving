# 层精度大空间：真实GPU检验

32层各有FP16/NF4/FP4三种选择，共1,853,020,188,851,841种配置。33份训练画像覆盖三个局部成本模型的精度模式；变量消元在完整配置域内求解，不是在33个已测配置中选赢家。

已完成并计费 71 个进程，共 1516.40 秒；预算14400秒。
其中33份训练画像的实际进程费用为714.16秒，含加载、量化、预热和采集。
本批固定请求内视觉复用和前缀KV；各层使用既有FP16/NF4/FP4实现，Graph与缩放预计算关闭。

## 独立混合配置上的成本预测

|模型/上下文|训练配置|完整调用覆盖|中位误差|P95误差|登记目标|
|---|---:|---:|---:|---:|---|
|unary/exact|3|100.0%|11.28%|21.24%|False|
|unary/decode_cache64|3|100.0%|10.55%|19.81%|False|
|previous_layer/exact|9|100.0%|7.21%|15.43%|False|
|previous_layer/decode_cache64|9|100.0%|5.79%|11.74%|False|
|both_neighbors/exact|27|100.0%|3.98%|11.63%|True|
|both_neighbors/decode_cache64|27|100.0%|3.51%|11.37%|True|

预测以实际生成路径、张量形状和缓存长度为条件；完整请求耗时来自独立无画像进程。

## 完整请求与质量门

|配置|角色|FP16/NF4/FP4层数|请求中位ms|逐值一致|开发质量门|
|---|---|---|---:|---|---|
|train_bb2a7914829498df_plain|calibration|32/0/0|1251.99|True|True|
|train_bae8b6feb0540e42_plain|calibration|0/32/0|1094.07|False|True|
|train_719f2a0a871acfe2_plain|calibration|0/0/32|1125.40|False|True|
|heldout_0_plain|heldout_timing|11/15/6|1098.05|False|True|
|heldout_1_plain|heldout_timing|10/11/11|1074.99|True|True|
|heldout_2_plain|heldout_timing|11/13/8|1134.70|False|True|
|heldout_3_plain|heldout_timing|12/10/10|1096.13|False|True|
|heldout_4_plain|heldout_timing|11/9/12|1111.66|False|True|
|heldout_5_plain|heldout_timing|14/8/10|1095.28|False|True|
|heldout_6_plain|heldout_timing|15/7/10|1153.28|False|True|
|heldout_7_plain|heldout_timing|12/11/9|1086.46|False|True|
|confirm_nf4_reference_0|confirmation|0/32/0|1087.82|False|True|
|confirm_unary_0|confirmation|8/8/16|1059.11|False|True|
|confirm_previous_layer_0|confirmation|4/9/19|1094.90|False|True|
|confirm_both_neighbors_0|confirmation|10/11/11|1060.74|False|True|
|confirm_nf4_reference_1|confirmation|0/32/0|1149.58|False|True|
|confirm_unary_1|confirmation|8/8/16|1053.33|False|True|
|confirm_previous_layer_1|confirmation|4/9/19|1096.93|False|True|
|confirm_both_neighbors_1|confirmation|10/11/11|1075.31|False|True|
|full_confirm_nf4_reference_0|confirmation|0/32/0|1099.17|False|True|
|full_confirm_unary_0|confirmation|0/10/22|1085.20|False|True|
|full_confirm_previous_layer_0|confirmation|9/9/14|1025.69|True|True|
|full_confirm_both_neighbors_0|confirmation|11/12/9|1077.31|False|True|
|full_confirm_nf4_reference_1|confirmation|0/32/0|1107.98|False|True|
|full_confirm_unary_1|confirmation|0/10/22|1096.97|False|True|
|full_confirm_previous_layer_1|confirmation|9/9/14|1092.61|True|True|
|full_confirm_both_neighbors_1|confirmation|11/12/9|1064.81|False|True|

## 独立块内相对NF4的完整请求改善

|成本目标|因子模型|块0|块1|两块均值|
|---|---|---:|---:|---:|
|首问题|unary|2.64%|8.37%|5.51%|
|首问题|previous_layer|-0.65%|4.58%|1.96%|
|首问题|both_neighbors|2.49%|6.46%|4.48%|
|完整三问|unary|1.27%|0.99%|1.13%|
|完整三问|previous_layer|6.69%|1.39%|4.04%|
|完整三问|both_neighbors|1.99%|3.90%|2.94%|

来源：本目录results.json逐进程费用、输出哈希和完整逐项质量结果；原始输出保存在运行目录。
作用域/精度因子优化不替代完整输出检查。首次问题成本目标的数学最优与整个程序的质量约束最优分别报告。
