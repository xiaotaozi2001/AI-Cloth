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
```

## 使用

1. 在同一环境中启动 Houdini，使用 Install Asset Library 加载 build/AI_Cloth_Repair.hda。创建 AI Cloth Repair | Mesh。若没有继承环境变量，手动设置 External Python 和 Worker Script。
2. 第一口接布料，第二口接封闭、朝外的碰撞体。两路均需固定拓扑、相同空间和米制单位。使用已解包的三角形或凸四边形。
3. 设置首尾帧和接触间距。可用浮点点属性遮罩锁定局部，零表示保护。点击 Bake Repair。
4. 对照 hits_before、hits_after、repair_mm 和 gap_after_mm 检查输出。另存结果，保留输入缓存。

**限制**　仅按整帧检查。小数帧可能报错，插值后仍可能穿插。修改参数、范围、拓扑、遮罩或输入后必须重新烘焙，原型无法自动识别所有缓存变化。暂不保证布料自碰撞或多层解缠。

## 源码

- [参数界面](src/ai_cloth/ui) 与 [Houdini 适配](src/ai_cloth/houdini)
- [模型与几何](src/ai_cloth/core)、[接触检测](src/ai_cloth/collision) 与 [局部修复](src/ai_cloth/repair)
- [可选 Houdini MCP 接入](integrations/houdini_mcp/SETUP.md)
- [第三方来源与许可](THIRD_PARTY_NOTICES.md)
