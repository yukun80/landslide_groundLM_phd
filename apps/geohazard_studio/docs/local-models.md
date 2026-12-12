# 本地模型、离线模式和费用控制

[返回软件首页](../README.md) · [上一节 · 批量生产](batch-pipeline.md) · [下一节 · 数据与接口](design.md)

所有配置仅保存在本机 .env，字段见 [配置示例](../.env.example)。更改后重启工作台。不在配方、浏览器或日志中保存密钥。外部模型通过服务调用，权重、推理服务及其依赖单独准备。

## 选择生成方式

|方式|provider|传输内容|
|---|---|---|
|本地视觉与 DeepSeek 协作|qwen_deepseek 或 xiaomi_deepseek|本机阅读编号图，向文字服务提交通过检查的观察、实例编号、统计、拒答条件及适用规则，不传图像|
|纯本地视觉|qwen 或 xiaomi|本机模型直接读取编号图和提示词，返回 T1～T5|
|云端视觉|gemini 或 openai|发送编号图和提示词，需确认影像允许外发|
|离线事实模板|local|无需模型，按事实填入待复核的文字|

默认 STUDIO_OFFLINE=1，禁止外部地图查询与付费接口，仍可访问环回地址上的本地模型。测试区可使用内存模拟接口，返回示例文本和几何候选。正式工作区未配置双模型时界面默认本地模板。批量配方省略 provider 时默认 qwen_deepseek。

## 单卡启动顺序

仅在已准备好独立服务环境的机器上执行。先以 bash scripts/check_model_services.sh 查看本工作区管理的进程。按所用方案执行对应步骤。

```bash
bash scripts/start_xiaomi_lens.sh
bash scripts/check_model_services.sh
bash scripts/stop_xiaomi_lens.sh
bash scripts/start_qwen35.sh
bash scripts/check_model_services.sh
bash scripts/stop_qwen35.sh
```

- 开始分割前启动 Xiaomi 服务。在 B 阶段可设 SAM2_DEVICE=cpu 减少显存争用，或关闭配方 refine_sam2。C 阶段开始释放批处理持有的 SAM-2。首选 pause_before_text，切换模型后再继续。使用同一 Xiaomi 服务直接生成文字时无需切换。
- QWEN_BIN 指向独立环境的 bin，QWEN_WEIGHTS 指向本机 Qwen3.5-4B 目录。默认 QWEN_COMMAND 使用 transformers serve，需要该环境装好视觉服务依赖。也可自行启动 vLLM 或 Ollama 的兼容服务，填写 QWEN_BASE_URL、QWEN_MODEL 和可选 QWEN_API_KEY。默认地址 http://127.0.0.1:8811/v1。
- XIAOMI_WEIGHTS 指向 Xiaomi-Lens-0 权重。该模型需要独立服务程序。在 XIAOMI_COMMAND 填写本机启动命令，可用 {weights} 和 {port} 占位。若服务已经运行，仅填写 XIAOMI_LENS_URL、XIAOMI_SEGMENT_URL。程序不加载主仓库模型代码。
- 脚本以参数列表启动程序，只管理本工作区登记且身份相符的进程。默认最低空闲显存 12000 MiB，可按独立实测调整 QWEN_MIN_FREE_MIB 或 XIAOMI_MIN_FREE_MIB。健康检查路径、端口和客户端地址需相互匹配。服务日志在 workspace/logs。
- 给启动脚本加 --mock 可单独检查进程与端口。该服务不会加载权重。正常模型请求拒绝带有模拟标识的返回值。软件验收请使用[隔离测试区](batch-pipeline.md)。

## HTTP 约定

Qwen 使用 /chat/completions，消息包含文字和 image_url。Xiaomi 的 /vision 接收 prompt 和 image_base64，返回 answers 对象或 text 中的 JSON。观察阶段要求 observations 字符串数组和 instance_ids 整数数组。生成阶段要求 T1～T5 五个非空字符串。

Xiaomi 的 /segment 接收 image_base64、points 和 box，需返回同尺寸二值 PNG 的 Base64 字符串 mask 与可选的 0～1 置信度 score。前景取 255。分割服务只接收光学图，文字服务的视觉输入使用编号叠图。

## 费用与异常

- 外部服务需主动设置 STUDIO_OFFLINE=0。双模型模式需要 DEEPSEEK_API_KEY，可自定 DEEPSEEK_BASE_URL 与 DEEPSEEK_MODEL。工程默认 deepseek-flash，兼容配置 deepseek-chat 和 deepseek-reasoner 映射为关闭与开启思考。上线前按[服务商的模型说明](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)复核可用名称。
- Gemini 使用 GEMINI_API_KEY、GEMINI_MODEL。Qwen-VL 等兼容视觉服务使用 OPENAI_BASE_URL、OPENAI_MODEL、OPENAI_API_KEY。单次研判需配置 STUDIO_INTERACTIVE_LIMIT，批次用 max_paid_calls。二者各自计次，默认均为 0。
- 发出付费请求前先登记一次。相同请求和标注版本命中缓存不占新额度。连接失败只在建连阶段有限重试。已发出而未获得可判定结果的请求保持占额，需对照服务商记录。次数上限无法保证固定金额。
- 响应结构错误、编号不符、缺模态越界会中止该项。查看失败信息和本机 cache 中的原文。更正服务输出并修改模型版本或地址后重试，防止重复使用坏缓存。严禁把模拟结果列作人工真值。
