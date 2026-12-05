# 给另一台 Windows 电脑的 AI：安装 N01 录制入口

复制以下内容给另一台电脑上的AI。这里要求安装和检查，真人操作由用户完成。

```text
请帮我更新/安装 VALORANT Agent Lab 的 N01 真人接管录制环境，并打开中文入口。
仓库：https://github.com/wly-lizhong/valorant-agent-lab
分支：windows-recorder（不要使用main）

先读项目AGENTS.md、docs/worklog/STATUS.md、docs/navigation-stall-correction.md。
优先找这台电脑已有的项目目录。保留全部本地修改、runs里的录制、地图和工具；
先git status和fetch，再安全更新。没有项目才clone --branch windows-recorder。
不得reset --hard、git clean、强推或覆盖未上传录制；有分叉先核对差异。

核对Git、64位Python 3.10–3.13（推荐3.11）及磁盘空间。
在项目内运行 python scripts/start_windows.py --setup-only，复用可用资源。
这会准备固定版本CA-VAL-AIM、Lotus地图及本机录制依赖；不要装训练GPU框架、
下载模型、启动训练或复制整套历史实验。

运行 .venv-windows/Scripts/python.exe scripts/record_navigation_correction.py --check。
确认新入口只有N01一条训练题，case ID为0c0b1497fe411d97，自动前缀154步。
题包已经随代码提供，不用下载云端题包。身份校验失败不能改哈希或跳过校验。
确认后打开 start_navigation_correction.cmd。不要替我操作并制造专家示范。

告诉我操作：选N01开始，松开键鼠等约8秒自动重放；出现提示后Enter接管，
沿前方右侧通道转正，自然连续走到终点。本题无敌人，不开枪、不刻意挂机。
任务完成后Enter保存；失败或失去控制按Esc放弃重试。只录1条，旧题不用重录。

检查GitHub CLI和gh auth status；缺登录时让我本人完成gh auth login，
账号须有该仓库Release上传权限。录完显示1/1后点“上传成功示范”，
核对上传回执和附件确实存在。失败先保留runs/demonstrations-v215和runs/native，
不要让我重录或删除文件。此次不提交源码、不推送分支、不操作云服务器。

最后告诉我实际项目路径、代码提交、检查结果、启动入口，以及是否还需要我登录。
```
