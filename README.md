# Face Restoration Inference

## 项目简介
本项目提供一个面向人脸修复任务的推理脚手架，目标是模拟 FaceFusion 等项目在图像推理阶段的核心流程。仓库当前聚焦于数据结构、基础人脸检测与分析逻辑，以及推理模型管理器与基础增强模型，实现了完整的帧入栈→选脸→增强→合成的示例流程，方便团队后续接入更高质量的修复/增强模型。

## 功能模块
- **核心类型（`facerestoration/core/types.py`）**：封装 `VisionFrame`、`Face`、`BoundingBox` 等数据结构，统一图像帧与人脸标注的表示形式。
- **人脸检测（`facerestoration/face_detection/detector.py`）**：基于 MediaPipe 的人脸检测器，完成检测框、置信度以及五点关键点的提取。
- **人脸分析（`facerestoration/face_analysis/`）**：提供检测结果到 `Face` 对象的转换与简单匹配逻辑，可在目标帧与参考帧之间对齐对应人脸。
- **推理模型管理（`facerestoration/inference/manager.py`）**：定义模型注册与获取的接口，负责按命名空间懒加载增强模型。
- **图像工具（`facerestoration/utils/image.py`）**：涵盖 ROI 提取/粘贴、羽化蒙版、色彩空间转换等基础图像处理函数。
- **增强模块（`facerestoration/processors/modules/`）**：提供 FaceFusion 风格的人脸增强与整帧增强入口，内置 `SimpleFaceEnhancerModel`/`SimpleFrameEnhancerModel` 作为占位实现。

> 📝 内置增强模型为占位实现，主要用于演示流程；如需实际部署，请替换为符合业务的推理模型（如 GFPGAN、Real-ESRGAN 等）。

## 目录结构
```
FaceRestorationInference/
├── README.md
├── requirements.txt
└── facerestoration/
    ├── __init__.py
    ├── core/
    │   ├── __init__.py
    │   └── types.py
    ├── face_analysis/
    │   ├── __init__.py
    │   ├── face_analyser.py
    │   └── face_selector.py
    ├── face_detection/
    │   ├── __init__.py
    │   └── detector.py
    ├── inference/
    │   └── manager.py
    ├── processors/
    │   ├── __init__.py
    │   └── modules/
    │       ├── __init__.py
    │       ├── face_enhancer.py
    │       └── frame_enhancer.py
    └── utils/
        ├── __init__.py
        └── image.py
```

## 实现流程概览
1. **帧构建**：利用 OpenCV 读取图像并封装为 `VisionFrame`，统一使用 BGR 色彩空间。
2. **人脸检测**：调用 `detect_faces` 获取检测框、置信度与关键点。
3. **人脸对象生成**：通过 `create_faces` 将检测结果转换成 `Face` 对象，并在需要时利用 `select_faces` 与参考帧对齐目标人脸。
4. **推理模型选取**：`InferenceManager` 负责根据命名空间与模型列表返回（或懒加载）模型实例，为后续人脸增强、整帧增强等步骤提供接口。
5. **图像合成**：增强结果可借助 `paste_roi`、`create_feather_mask` 等方法回贴到原图，实现过渡自然的融合效果。

## 环境依赖
- Python 3.10 及以上（建议使用虚拟环境）
- NumPy ≥ 1.24
- OpenCV-Python ≥ 4.9
- MediaPipe ≥ 0.10

如需 GPU/加速，请参考 MediaPipe 官方文档配置对应的运行环境。

## 安装与部署
1. 克隆仓库（或下载源码）：
   ```bash
   git clone <repo-url>
   cd FaceRestorationInference
   ```
2. 创建并激活虚拟环境（可选）：
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
4. 根据业务需求替换默认的增强模型实现（例如接入 GFPGAN/Real-ESRGAN），确保 `InferenceManager` 中注册的模型可用并可选支持 GPU。

## 快速上手示例
以下示例演示如何加载图像、检测人脸并构造人脸对象，便于后续接入自定义的人脸增强模型：
```python
import cv2
from facerestoration import VisionFrame
from facerestoration.face_detection import detect_faces
from facerestoration.face_analysis import create_faces

# 读取图像并封装为 VisionFrame
image = cv2.imread("samples/portrait.jpg")
frame = VisionFrame(image, color_space="BGR", name="target")

# 人脸检测
bboxes, scores, landmarks = detect_faces(frame)
faces = create_faces(frame, bboxes, scores, landmarks)

for face in faces:
    print(face.bounding_box, face.score)

# 在此处接入自定义的增强或修复模型逻辑
```

## 开发建议
- **替换增强模型**：将业务所需的修复模型封装在 `processors/modules/` 下，并实现 `run` 方法以满足 `InferenceModel` 接口。
- **单元测试**：为关键函数（例如 `detect_faces`、`paste_roi`）编写测试用例，确保在不同图像尺寸与色彩空间下稳定运行。

## 常见问题
- **MediaPipe 安装缓慢或失败**：可尝试升级 `pip` 或使用国内镜像源；若需 GPU 支持，需另行安装对应版本的依赖。
- **增强效果一般**：默认的 `SimpleFaceEnhancerModel` 使用双边滤波对结果进行平滑，主要用于流程演示，可根据需求替换为更强的模型。

如在集成或扩展过程中遇到问题，欢迎通过 Issue/PR 反馈改进建议。
