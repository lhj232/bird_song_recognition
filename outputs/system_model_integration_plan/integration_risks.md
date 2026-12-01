# 接入风险清单

生成时间：2026-11-25

| # | 风险 | 证据 | 缓解 | 等级 |
|---|---|---|---|---|
| R1 | **系统“FA2”实为 A42**，与最终推荐 B42 不一致 | `model_config.py` 中 checkpoint = `aabcbd0bde93…` | 接入 B42 并重命名 A42 为“HeadCrop 对照” | **高** |
| R2 | 系统滑窗（5 s/hop 2.5 s）≠ 评估协议（5 等间隔窗） | `model_config.py` WINDOW/HOP；评估脚本 | 界面不得把 43.81% 标为“系统准确率” | 高 |
| R3 | Perch 需 ONNX Runtime + 43 MB 模型 + CPU 编码（37.8 ms/窗） | `perch_smoke_test.json` | 首次加载预热；对比页标注 CPU | 中 |
| R4 | Perch-MLP/Fusion **无独立测试成绩** | `metrics_comparison.csv` 无 test 行 | 界面显式标“无独立测试” | 高 |
| R5 | Fusion 需两路特征，缺任一路无效 | `fusion_model.py:28` | Adapter 内强制检查两路输入 | 中 |
| R6 | 四模型同驻显存 ~570 MB | 141.4 MB/模型 | 默认只加载 2 个；其余按需加载 | 低 |
| R7 | Perch 许可（第三方） | 模型卡 | 界面/文档保留来源与许可声明 | 中 |
| R8 | B43/B44 若并列展示会被误读为新架构 | 三者同架构 | 标注“同架构不同种子”，不列入默认 | 中 |
| R9 | 历史记录已落库 `model_name` | `recognition.py` | 重命名需保留旧 name 映射，避免历史记录显示错乱 | 中 |
| R10 | 拓扑 M1/M2 若误注册会要求 topology cache | `model_service._get_topology_cache` | 不注册；仅在实验文档中保留 | 中 |
| R11 | 前端构建需 `vue-tsc` 类型检查 | `package.json` build | 修改 `ModelInfoItem` 时同步类型 | 低 |
| R12 | WABAD 页面若被误当成“再推理入口” | 无推理接口 | 页面只读静态 JSON，不调用 `/predict` | 中 |
