# 数据与接口

[返回软件首页](../README.md) · [上一节 · 操作手册](guide.md) · [下一节 · 验收报告](acceptance-report.md)

## 独立结构

```text
本地只读清单与原图 → 适配器 → 统一样本及 SQLite 审核记录
                             ↓
浏览器 ↔ FastAPI ↔ 栅格处理、SAM-2、地图叠加、事实与编号提示图
                             ↓
                模型草稿 → 人工核对 → 规则和案例 → 审计与导出
```

backend/api 管理交互，backend/schemas 定义记录，backend/core 完成处理，frontend/src 提供四个页面。生产页面由后端提供。开发时可先启动后端，再运行前端的 npm run dev，代理默认连接 8765 端口。

## 原始数据

- GDCLD 按 jsonl/sample_index_*.jsonl 的 cleaned_image、cleaned_mask、cleaned_valid_mask 配对。
- mm-dataset 按 list_06/train.txt 或 val.txt 的样本名读取 rgb、dem、insar_vel、label 四份同名 TIFF。图层以 RGB 为准，必要时将其他图层最近邻配准。南向朝上的样本统一翻转到北向朝上用于显示，导出记录翻转标志和变换信息。
- GVLM 使用 img1_HR.tif、img2_HR.tif 与 label.tif。默认只读四个 1024×1024 窗口。可在 IMPORT_ROOT 下提供自定义清单，字段 id 为场景目录名，window 按左上列、左上行、宽、高排列。不外挂地形，不把常规雷达图当作形变图。
- 通用格式先设置 IMPORT_ROOT。LabelMe 读取外置图像及多边形、矩形。COCO 支持多边形及压缩和非压缩 RLE。按单类滑坡合并，混有其他类别须先选出目标标注。
- 通用 GeoTIFF 清单使用以下结构。省略辅助图层即可。地理矢量默认 WGS84。可用 paths.mask 代替 geojson，paths.valid 指定有效区，paths.coherent 指定外部二值相干有效区。还可加 IR、MS、SAR、Before。单窗口上限 16777216 像素。

```json
{"samples":[{"id":"event-001","paths":{"RGB":"after.tif","DEM":"height.tif","InSAR":"motion.tif"},"geojson":"landslides.geojson"}]}
```

## 数值与事实

原始浮点路径及统计、可视化、有效区和导出信息分开记录。保留符号和零值，排除文件声明的无效值、非有限值、-9999、-32768 及极端填充值。仅有伪彩图时禁止反算物理量。使用前须确认浮点高程以米为单位、文件已按实际物理数值存储。

形变使用对称色带，地形以 31×31 像素局部均值为参照，派生坡度、坡向及多方向阴影。沿最陡下降方向的像元序列仅供地形参考。道路距离按局部米制投影计算，50 和 100 米条件分割使用严格小于，范围统计包括边界。负形变原值条件仅表示符号，不能据此认定灾害活动性。

## 接口及存储

- POST /api/datasets/import 选择来源和清单。GET /api/samples 提供可用图层和审核信息。
- POST /api/sam2/encode 和 /api/sam2/predict 接收样本 id、像素点 [x,y,0或1] 和矩形 [x1,y1,x2,y2]。返回二值 PNG、轮廓和耗时。内存最多保留两张，磁盘另存可恢复的特征。
- 样本接口 /api/samples/{id} 下提供 view、mask、audit、osm、vectors、gis、som、draft 和 review。修改掩码与审核时校验版本。
- 本地模型 POST 接收 prompt 与 image_base64，返回 answers 对象或 text 中的 JSON。五项键为 T1 至 T5，值为字符串。外部服务仅在主动选择后调用。
- GET /api/knowledge 读取两库及报告。POST /api/export 支持 preview、reviewed。每包保存 benchmark.json、benchmark.jsonl、rules.json、cases.json、leakage_audit.json、manifest.json 和相应视图文件。
- 工作区分为 database、cache、knowledge、annotations、exports、logs。测试用 checks 子目录与主库分开。空间校验比较来源编号、整图指纹、光学指纹、近似图像及地理范围。近似哈希差异至多 2 位、范围缓冲 0.002 度或中心距不超过 200 米会告警。只覆盖本次输入和配置的参考清单，不能代替独立区域的时间与地理核验。
