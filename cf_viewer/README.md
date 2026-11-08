# CF Observatory

独立、只读的 CF 日志分析模块。只依赖 Python 3.10+ 标准库和浏览器，不导入训练代码，不请求 LLM，也不写入实验目录。

在仓库根目录运行，路径换成需要查看的实验。

```bash
python3 cf_viewer/viewer.py data/cf_logs/20261106_234241_918526_csi300_0_MiniMax-M3 --port 8765
```

浏览器打开 http://localhost:8765 。右上角可手动重新读取数据。界面不会根据日志修改、停止或重启训练。

导出可直接双击打开的独立 HTML 快照，包含完整日志和原始实验产物，使用现代 Chrome / Edge 的 DecompressionStream 解压。导出文件固定在导出时刻，在线界面可手动刷新。

```bash
python3 cf_viewer/viewer.py data/cf_logs/20261106_234241_918526_csi300_0_MiniMax-M3 \
  --export cf_viewer/output/csi300-latest.html
```

## 查看内容

- 总览显示 Test / Validation 的 11 项逐轮指标、所有轮次的提案、替换、接口及校验错误数量。点击曲线节点或轮次进入回放。
- 父因子回放按表达式关联事件，并使用保存的 factor ID / chain ID 查谱系。展示父代选择来源、删除贡献、初始理解、每项干预的公式修改、假设、预测方向、实测和预测误差。
- 子代视图包含全部 proposal，包括无效和未入池项，展示证据引用、评分、相关性 / 贡献门槛、等价组代表、最终决定。日志没有评分时明确标记缺失，不推测拒绝原因。
- LLM 视图按父因子、任务和 attempt 对齐请求 / 响应 / 错误，展示完整 system prompt、user prompt、响应、重试时间和 finish reason。保存于 response 中的 `<think>` 原文可以单独查看。仅记录 `reasoning_chars` 而没有文本的独立推理字段无法还原。
- 完整池显示全部成员、训练 RankIC、cost、OLS 权重和本轮新增成员。
- 因子谱系展示每条种子链的历次保留 / 替换和完整 memory。轮次内历史视图仅包含此前轮次，实际送给模型的历史以当次 user prompt 为准。
- 全部事件支持类型筛选、全文检索、分页和原始 JSON 下载。其他未专门渲染的字段均可在详情中展开。
- 文件视图覆盖实验目录的 JSON、JSONL、日志、文本、PNG 和 NPY。原始数组可下载，收益图可直接预览。

## 数据边界

JSONL 中断行或损坏行会保留原文并列出警告。完成状态由轮次 update、pool 与 metrics 的存在决定，不能据此判断未完成任务的进程是否还活着。并发 LLM 事件按日志行号保留顺序，耗时取日志值。旧版反事实字段 `delta_cf / pool_credit / signal_distance` 也可显示。

HTTP 服务仅绑定 127.0.0.1，只提供所选实验的文件。stdout.log 可以是现有启动目录的软链接。页面无 CDN、字体或其他外部网络依赖，日志均以转义文本呈现。新模块的源文件集中在此目录；生成物放在 output/。

验证命令

```bash
python3 -m unittest discover -s cf_viewer -p 'test_*.py'
node --check cf_viewer/static/app.js
```
