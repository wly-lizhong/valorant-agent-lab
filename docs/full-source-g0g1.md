# 完整源策略 G0/G1：运行与证据

本入口属于独立 `csgo-full-v1` 协议，仍只控制 CA-VAL-AIM 训练模拟器。旧 Windows 录制和八头 BC 入口保持原协议；此批没有新录制格式、没有学习更新。

## 代码与契约

- `sequence/source_runtime.py`：保留 52 输出、23×15 类索引、源默认开关、独立 MT19937 随机流及有序记忆。Ctrl/Shift/切枪/右键参数存在，但执行屏蔽。
- `sequence/full_source.py`：加载全源视觉、记忆和五个原始输出层；检查所有输出层参数逐元素一致。只将投影后的玩家 RGB 送入网络，后台坐标和视线只供评分。
- `SourceActuator.cs`：物理60Hz，`floor(k*60/16)` 窗口；本次转角只在当前剩余 tick 内消费一次。连续键可保持至替换，错过下一窗口则释放。不同 episode/epoch、重复和迟到指令不能补发。
- `AgentBridge.Source.cs`：reset、start、step、exchange、observe、pause 的独立接口；真实时间推进不等待推理，最新画面替换旧未处理画面。逐 tick 执行事实保存到引擎运行目录。
- `scripts/probe_source_decoder.py`：从已固定作者文件中只执行纯解码片段，核对400步动作及完整随机状态；不导入其真实键鼠控制模块。

`author_runtime` 保留作者概率动作、跳跃倍率、停滞随机动作和状态重置；`network_only` 关闭这些辅助，保留概率开火/跳跃/换弹和源限幅。不能将前者的辅助效果说成网络本身学会。

横向先限幅±300源单位，纵向保留原输出，角度按0.00096弧度/单位换算。正X向右，正Y向下；不经过九档，不乘16/20。新通道的角度环绕中间计算使用双精度，防止小量分摊时反复消去。

## 投影和时间边界

profile 必须让 `width/height == render_width/render_height`，至少640×360。先从实际 viewport 按角度裁剪，再一次缩到280×150。目标相机水平FOV读取实际值；源90°仍为明确假设，不是已经完成官方相机校准。旧256×144图不能作为新入口的原始图。

`source_step` 只用于 lockstep；真实时间用 `source_start` 后的 `source_exchange`。后者提交当前决策并取得下一可用画面，减少额外往返。每次记录 observation、episode/epoch、采样时间、提交回执及逐tick事实。迟到可以按顺序更新当前回合 h/c，但不补发过时动作；接管或 reset 必须让 Python actor 同步 reset。

WL22新增原始字节通道：`FullSourceEnv`默认协商`raw-bytes-v1`，小型JSON响应后跟固定长度RGB字节；不压缩、不改颜色、不调整分辨率。旧录制和八头环境继续使用原JSON协议。客户端核对协议、尺寸和完整长度，不能把未知引擎的返回值当作成功协商。`binary_rgb=False`保留诊断用的原Base64通道。

实时调用顺序为`frame = env.reset(seed)`、必要的独立策略预热、`frame = env.start()`，随后用返回的新回合身份调用`actor.reset(...)`。`start()`先用零按键、零转角且零物理步预热协议，再重置回合并开启时钟；预热既不是游戏轨迹，也不是专家标签。不可沿用预热前的h/c。执行器同时检查墙钟截止和模拟tick，主线程停顿不能让过期鼠标量在追帧时补执行。断线更换RPC client后，`reset()`会重新协商字节通道；调用方仍须用新回合身份重置actor，不能继续旧h/c。

图像捕获与策略计算各有延迟；短工程测试通过不等于长期实时性能或Windows低配验收。若实时门失败，F0入口会拒绝继续，不改变通过标准。

## 最小运行方法

先按[服务器资源说明](server-resources.md)配置四类 `VALAB_*_ROOT`，使用服务器隔离源码和重建后的隔离引擎。完整模型和原始图留在实例盘，本机只取小型摘要。以下变量由操作者指向已核验路径，不下载“最新模型”替代固定模型。

```bash
cd "$SOURCE"
export PYTHONPATH="$SOURCE/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q tests/test_environment.py \
  tests/test_source_runtime.py tests/test_source_transport.py \
  --basetemp "$VALAB_TMP_ROOT/source-check"
dotnet run --project tests/source_actuator/SourceActuatorCheck.csproj
python scripts/probe_source_decoder.py \
  --author-script "$PINNED_AUTHOR_SCRIPT" --output "$RUN/decoder-parity.json"
python scripts/probe_source_engineering.py \
  --root "$SOURCE" --reference "$SOURCE_EXPORT" \
  --realtime-seconds 60 --output "$RUN/engineering"
python scripts/probe_source_connection.py \
  --root "$SOURCE" --scenario "$RUN/engineering/scenario.json" \
  --output "$RUN/connection.json"
```

工程门通过后才能执行固定6场景×2配置F0，最多30模拟秒/局、20分钟墙钟。报告必须包含`execution_audit_version >= 2`，将接受未执行及部分转角计入漏期；旧R3提交口径的`passed`不能使用。没有优化器调用，也不会覆盖源权重。以下是复现命令，不表示本批还需要重复运行已经完成的12局。

```bash
python scripts/evaluate_full_source.py \
  --root "$SOURCE" --reference "$SOURCE_EXPORT" \
  --gate "$RUN/engineering/report.json" --output "$RUN/F0"
```

本批固定模型A诊断另用：

```bash
python -m valorant_lab.sequence.controlled_diagnostic \
  --root "$SOURCE" --b003 "$B003_713" --b009 "$B009_713" --output "$RUN/A"
python scripts/summarize_controlled_diagnostic.py "$RUN/A" --output "$RUN/a-summary.json"
```

A入口固定4次预检、40局、10模拟秒/局、60分钟墙钟；输出目录存在则拒绝覆盖。外层作业需用既有资源包装器设置进程级临时目录、独占锁和硬超时。本批私有作业已留独立退出记录；不要将这些命令当成无限自动重启脚本。

## 结果解释与下一步

本批真实结果见[WL21](worklog/2026-12-02.md#wl-20261202-21)。距离矩阵改变出生位置，会同时改变可见背景；敌人头部相对身体有动画偏移。已保留实际头部角差，不能把名义0°等同于头部精确对齐，也不能将某一因素直接认定为唯一根因。

目前不要批量补录。WL22已完成实时门和F0；后续另做G2录制协议和6条技术试片，经过画面/输入/回放验收后才扩大正式示范。最终test不用于此批工程或调参。

## 后续修复与验证状态

WL21的B4未通过记录保留为历史。WL22完成原字节传输、响应等待、墙钟期限和剩余角度修复；60秒R4实际执行门通过：928正常提交中2迟到、0接受未执行/部分转角，p95 33.46ms、p99 41.68ms。源实时进程使用240 FPS渲染调度上限，物理保持60Hz、策略平均16Hz；不是保证实际渲染一定达到240 FPS。F0两模式共12局完成，通关0/12；24项相关回归及真实断线重连通过。详见[WL22修复报告](worklog/2026-12-02-realtime-repair-report.md)。G2录制和Windows手感尚未验收，本批没有学习更新。

WL21原资源采样线程因缺少可选`psutil`依赖失败，未得到该批连续CPU/GPU均值。WL22已实际使用无此依赖的有界采样器：R4整个工程进程GPU均值17.23%，F0前60秒均值47.97%，具体负载范围见报告。不能以局部采样代表全程，也不能用收尾空闲值代替负载。

```bash
python scripts/sample_runtime_resources.py \
  --pid "$JOB_PID" --seconds 60 --interval 3 --output "$RUN/resources.jsonl"
```
