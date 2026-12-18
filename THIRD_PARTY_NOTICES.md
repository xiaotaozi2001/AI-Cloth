# 第三方来源

- [NeDO](https://github.com/zhojyu/nedo/tree/7fdfb8c074c44d8257089f992e37cb431ed58933) 由 Jingyu Zhou 等作者开发。上游代码采用 Apache-2.0，本项目从用户安装的上游目录加载网络与权重。
- [dcc-mcp-houdini](https://github.com/dcc-mcp/dcc-mcp-houdini) 为可选开发工具。参考版本 0.33.2，Copyright (c) 2026 Long Hao，MIT。感谢 [loonghao](https://github.com/loonghao)。
- 外部环境使用 [PyTorch](https://github.com/pytorch/pytorch)、[NumPy](https://github.com/numpy/numpy)、[SciPy](https://github.com/scipy/scipy) 和 [libigl Python 绑定](https://github.com/libigl/libigl-python-bindings)。面片检测依赖 igl.copyleft.cgal，请在分发集成环境前单独核对所用模块的许可。
- Houdini 及 hou 模块由 SideFX 提供，需用户自行安装。
- 独立 GPU 环境还会用到 [NVIDIA Warp](https://github.com/NVIDIA/warp)、[Triton](https://github.com/triton-lang/triton)、[trimesh](https://github.com/mikedh/trimesh) 和 [PyYAML](https://github.com/yaml/pyyaml)。Windows 测试使用了社区维护的 [triton-windows](https://github.com/woct0rdho/triton-windows)。

各项目的授权条款适用于其各自内容。仓库不捆绑上述第三方库、模型权重、上游资产或 Houdini 软件。
