# CV

使用 `detect_colored_square_panels` 在 BGR 图像中检测正对相机的红、绿、蓝色方形挡板。检测结果按挡板中心点的 x 坐标从左到右编号（从 1 开始），最多返回四个面积最大的有效目标。

```python
import cv2

from cv import detect_colored_square_panels

image = cv2.imread("frame.png")
panels = detect_colored_square_panels(image, min_area=400)
for panel in panels:
    print(panel.index, panel.color, panel.bounding_box)
```

`DetectedPanel` 包含颜色、编号、边界框 `(x, y, width, height)`、中心点和轮廓面积。若有效挡板少于四个，函数返回实际检测到的数量。

## 摄像头实时识别

在 `CV` 目录安装项目后，使用默认摄像头（设备 `0`）启动实时识别：

```powershell
uv run cv
```

程序会在预览窗口中显示当前处理帧率（FPS），并绘制检测到的挡板边界框，以及按从左到右排序的编号和颜色。按 `q` 或 `Esc` 退出。

可通过 `--camera` 指定其他摄像头，或通过 `--min-area` 过滤较小目标：

```powershell
uv run cv --camera 1 --min-area 1000
```