# AI Cloth

Houdini 22 的实验性布料穿插修复工具。输入已烘焙的布料和动画碰撞体，对局部布片进行 CPU 优化，保留遮罩外的点位置。可独立使用，无需运行 MCP 服务。

当前实现使用 [NeDO](https://github.com/zhojyu/nedo) 的预训练优化器，结合局部接触、边长、时间平滑与残留校正。它不包含官方完整的 GPU 动力学求解器。

## 本地构建

在项目根目录创建独立 Python 3.10 环境，以下示例使用 PowerShell。请使用可信来源的上游代码和权重。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
git clone https://github.com/zhojyu/nedo.git third_party/nedo
git -C third_party/nedo checkout 7fdfb8c074c44d8257089f992e37cb431ed58933
$env:AI_CLOTH_ROOT = (Get-Location).Path
$env:AI_CLOTH_PYTHON = (Resolve-Path .venv/Scripts/python.exe).Path
```

确认上游目录含 checkpoints/2026-12-05.pt。已有 NeDO 检出可设置 AI_CLOTH_NEDO 指向相同版本。在可用 Houdini 22 命令的环境中运行以下步骤。构建会拒绝覆盖已有的同名资产，请先另存旧版本。

```powershell
hython scripts/build_hda.py
hython tests/check_hda.py
.venv/Scripts/python.exe -m unittest discover -s tests
.venv/Scripts/python.exe tests/check_sleeve.py
```

`check_hda.py` 使用合成网格检查回放和缓存。配置外部 Python、NeDO 和权重后，还会模拟进程失败并检查上一版缓存。`check_sleeve.py` 会加载模型，验证两个运动袖口中只有指定区域可以移动。

## 使用

1. 在同一环境中启动 Houdini，使用 Install Asset Library 加载 build/AI_Cloth_Repair_v1_1_1.hda。创建 AI Cloth Repair | Mesh（类型 aic::garment_repair::1.1.1）。若没有继承环境变量，将 External Python 指向外部环境的 Python，将 Worker Script 指向 scripts/solve.py。1.1.1 使用新的缓存校验格式。从 1.0 或 1.1 迁移时保留旧节点，在新节点连接相同输入并重新烘焙。
2. 第一口接布料，第二口接封闭的碰撞体。可接入多个彼此分离的封闭网格，每个网格内部的面朝向须一致。工具会按首帧分别校正各网格的整体朝向。两路均需固定拓扑、相同空间和米制单位。使用已解包的三角形或凸四边形。
3. 设置首尾帧、接触间距、采样密度和可选位移上限。上限单位为毫米，0 表示关闭。可用首帧浮点点属性遮罩锁定局部，零表示保护。点击 Bake Repair。
4. 对照 hits_before、hits_after、repair_mm、gap_after_mm 和 new_self_hits 检查输出。最小顶点间距为正时，三角面仍可能穿插。unresolved_samples 为整段未解决的采样数。
5. 导出前点 Verify Entire Clip，核对整段输入、参数、模型和残留问题。交付时勾选 Strict Export，逐次检查全段，发现过期、缺样或未解决的碰撞会阻止输出。另存结果，保留原输入。

## 小数帧和回放

Samples per Frame 默认 4，在相邻整帧之间额外计算 0.25、0.5、0.75 三个时刻。可在 Extra Offsets 中填写额外快门偏移，例如 `0.125 0.875`。范围外透传，范围内未采样的时刻会报错。下游要读取相同的时间样本，单独导出整数帧后再线性插值会丢失帧间修复。

布料默认在相邻整帧间按点线性插值，碰撞体始终在实际时刻采样。上游已提供准确小数帧动画时，打开 Use Native Cloth Subframes。遮罩锁定与位移上限以所选输入采样方式为准。整帧使用 NeDO 局部优化，帧间插值修复位移，随后检测接触并局部校正。

写入前会检查数值、保护区和位移上限，失败时保留原缓存。普通预览校验当前样本的点位、速度与诊断数据，并检查关联整帧输入、首帧参考、参数和拓扑。只改动远处的输入帧时，需执行全段检查。外部求解文件缺失时可以离线预览旧缓存，无法通过严格导出。Strict Export 每次重新采样整段，并校验所有缓存样本，速度较慢。

**限制**　只验证实际采样的时刻。未实现连续时间碰撞检测。新增布料自交会被报告，暂不自动解缠。

## 独立的 NeDO GPU 环境检查

以下命令在已安装上游 CUDA 依赖的 Python 3.12 或更高版本环境中运行。可与 Repair 的 Python 环境分开。先按上文检出 NeDO 并确认权重文件存在。

Windows 上的一组实测组合为 RTX 2060 SUPER、Python 3.12、PyTorch 2.6.0+cu126、triton-windows 3.2.0.post21 和 warp-lang 1.20.1。使用其他显卡时请按 [Triton Windows 兼容说明](https://github.com/woct0rdho/triton-windows#1-gpu) 选择版本。

```text
python scripts/check_backend.py
python scripts/check_backend.py --smoke
python scripts/check_backend.py --reference build/sphere-reference
```

第一条检查当前 Python、CUDA、依赖和权重校验值。第二条使用官方 infer.py 执行短接触测试并检查接触能量。第三条使用原始 sphere.yaml 检查五层布料的 1,800 步和 181 个输出样本，需指定尚不存在的目录。只有实际运行并验证了接触，contact_verified 才会为 true。这些测试不能替代 Houdini Solver 的数值对照。

## 源码

- [参数界面](src/ai_cloth/ui) 与 [Houdini 适配](src/ai_cloth/houdini)
- [模型与几何](src/ai_cloth/core)、[接触检测](src/ai_cloth/collision) 与 [局部修复](src/ai_cloth/repair)
- [可选 Houdini MCP 接入](integrations/houdini_mcp/SETUP.md)
- [第三方来源与许可](THIRD_PARTY_NOTICES.md)
