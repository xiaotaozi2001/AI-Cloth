# 可选 Houdini MCP 接入

使用 Long Hao 的 [dcc-mcp-houdini](https://github.com/dcc-mcp/dcc-mcp-houdini) 操作 Houdini。该工具独立于布料修复进程。当前接入参考版本为 0.33.2。

1. 从上游仓库获取对应版本，按其安装说明为 Houdini 22 安装适配器，使用独立环境管理依赖。
2. 重启 Houdini，按上游说明连接受信任的本地客户端。先用只读操作确认当前场景和版本。
3. 在测试场景中加载本地构建的 HDA，检查两个输入及参数。修改或保存场景前先确认目标文件。

本目录不分发上游源码、二进制、设备配置或访问凭据。无需 MCP 时直接使用 HDA。
