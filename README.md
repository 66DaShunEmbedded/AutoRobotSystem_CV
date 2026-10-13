# AutoRobotSystem_CV

HKUST RoboMaster Internal 的 Python 视觉项目，支持独立的颜色识别和角度板检测。

**当前角度功能为开发原型，尚未通过比赛验收。** 已实测电脑相机预览、单板候选检测和姿态候选输出；仍存在检测闪烁、正对偏差与平面双解问题。真实比赛相机、实际板子、30 FPS 和连续五秒稳定识别尚待验证。

## 从这里开始

- 到场操作、相机标定、零参考和交接记录：[相机实测操作指南](docs/相机实测操作指南.md)。
- 文件职责、调用接口、配置和调试：[开发说明](docs/开发说明.md)。

## 安装与启动

需要 uv，安装方法见 [uv 官方文档](https://docs.astral.sh/uv/getting-started/installation/)。项目要求 Python 3.12 以上；uv 会按项目配置准备环境。

在包含本指南的角度功能分支/提交中，进入仓库根目录运行：

```bash
uv sync --locked
uv run python -m cv --mode angle --single-panel --camera 0 --capture-dir captures
```

如果画面来自错误相机，退出后尝试设备编号 1、2。窗口按 q/Esc 退出，按 s 保存原图及同名 JSON。未标定时显示 uncalibrated，属于预期。

macOS 本机已经有虚拟环境时，也可以直接运行：

```bash
.venv/bin/python -m cv --mode angle --single-panel --camera 0 --capture-dir captures
```

## 常用入口

```bash
# 原颜色程序，独立运行
uv run python -m cv --mode color --camera 0

# 已有实际相机配置的单板测试
uv run python -m cv --single-panel --camera 0 --config angle-config.json --capture-dir captures

# 四位置模式：首次需四个候选或预设位置
uv run python -m cv --mode angle --camera 0 --config angle-config.json

# 单张图片处理，输出 JSON 和标注图，不打开相机
uv run python -m cv --single-panel --image frame.png --output annotated.png

# 保存灰度、二值化、轮廓等中间图，不打开相机
uv run python -m cv.debug_angle frame.png --output-dir debug-output

# 自动检查，不需要接相机
uv run python -m unittest discover -s tests -v
```

默认任务是角度识别；颜色任务显式使用 --mode color。两者不同时检测。
旧的 `python main.py` 和 `python -m cv.angle_detection` 不再作为运行入口。

## 当前结果应怎样理解

- 检测流程：灰度/二值化 → 嵌套轮廓与几何筛选 → 八角点 → 姿态双解 → 零参考换算 → 状态及三类输出。
- 两个姿态候选都保留。最低投影误差不保证正确，自动检查通过也不代表真实识别通过。
- 实测侧转图片中的候选随转动方向变化，但使用假设相机参数，手持摆放也未精确测量，不能认定准确 ±30°。
- 固定阈值仍为 127。平板诊断中阈值 180 有改善，但没有据此修改默认参数。
- 使用 --simulate-camera 会采用假设参数；只用于明确标记的临时实验，不能作为真实标定或验收结果。

## 交接与 Git

源码、测试和 docs 应一起提交。captures/、calibration-frames/、debug-output/、.venv/ 和缓存目录被忽略，照片不会随源码 push。

现场结果需单独交接原图、同名 JSON、配置文件及实验记录。提交前检查 git status，避免加入临时图像或个人采集数据。
