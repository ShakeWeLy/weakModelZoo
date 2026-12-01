# HebrainGNN 实验待办

1. 接通真实 DTI/fMRI 数据 loader（替换 `dataset_name=synthetic`）
2. 补充五折交叉验证（对齐 project1_ADNI 的 CVTrainer）
3. TensorBoard 曲线写入 `runs/.../tensorboard/`
4. 消融：`freeze_encoders` / `residual_outside_act` / `sgc_k` / `neg_k`
5. analyze.py 支持导出预测与混淆矩阵
