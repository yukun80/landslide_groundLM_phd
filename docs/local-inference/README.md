# 本地滑坡推理

[返回项目入口](../../README.md)

使用第 7 轮最佳模型查看本轮 2,128 张测试图片，三个来源分别计分，再等权平均。
页面参考[小米官方演示](https://huggingface.co/spaces/SeerRay-Lab/xiaomi-lens-0)，增加中文样本浏览、辅助图、上传及批量结果。

- [定位框与彩色TIF](localization.md)：定位框、地理坐标、大图扫描与停止恢复。
- [启动与使用](usage.md)：浏览样本、上传图片、查看和下载结果。
- [测试样本](data.md)：来源、排重、有效区与限制。
- [代码与接口](implementation.md)：工具分类、输入输出和恢复。
- [定位与TIF检查](geospatial-checks.md)：坐标、分块、实际预测和页面操作。
- [历史 500 张检查记录](validation.md)：实际运行情况、证据及结果限制。

```bash
scripts/start_demo.sh
```

访问 http://127.0.0.1:7860 。使用现有 qwen3vl，默认仅本机可访问。
