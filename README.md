深度学习如何训练电力设备类数据集 输电塔杆航拍防震锤数据集的训练及 输电塔杆航拍防震锤缺陷检测数据集的训练 建立深度学习yolov8模型输电塔杆航拍防震锤检测及缺陷检测系统
@[toc]
收集整理的输电塔杆航拍防震锤数据集的识别与训练
输电塔杆航拍防震锤数据集识别 ![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c3b9ba63c15e43d3a70f968529b73105.png)
输电塔杆航拍防震锤缺陷检测数据集，缺陷分为锈蚀和倾斜，锈蚀为245张，倾斜为232张，识别图片为两千多张图片。输电线路数据集，缺陷图片4.4g，识别图片16.7g![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4b311372603b4bb7bb8c1f11422221fb.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ff568a8672854efa99022803f0e2c7b9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3f2612138d1d44548041623330e8f95a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5d6261a2c2c44dcab0c8237f6bf8124c.png)
输电塔杆航拍防震锤数据集（包括识别和缺陷检测），构建一个深度学习系统来处理这些数据。这个系统将涵盖模型训练、评估、推理以及部署的全过程。以下是详细的步骤指南：代码示例，仅供参考学习。

### 一、数据准备

#### 数据集概述
- **识别数据集**：2000多张图片，用于防震锤的定位与识别。
- **缺陷检测数据集**：
  - 锈蚀：245张
  - 倾斜：232张
- **分辨率**：5472x3078
- **总大小**：缺陷图片4.4GB，识别图片16.7GB

#### 目录结构建议
为了便于管理和使用，建议将数据集组织如下：

```
transmission_tower_dataset/
├── recognition/
│   ├── images/
│   └── labels/ (如果有的话)
├── defect_detection/
│   ├── images/
│   └── labels/
```

### 二、环境搭建

确保你的环境中安装了必要的库：

```bash
pip install ultralytics opencv-python-headless numpy tqdm albumentations
```

### 三、数据预处理

缺陷图片是一张一张单独挑选出来的，这些图片已经按照类别分好，并且每张图片都有对应的标签文件。如果没有现成的YOLO格式标签文件，你需要创建它们。

#### 标签转换（如果需要）

如果说数据是通过其他工具标注的（例如LabelImg），你可能需要编写脚本将其转换为YOLO格式（`.txt`文件）。

### 四、划分数据集

对于缺陷检测数据集，可以使用以下代码进行train/val/test划分：

```python
import os
import random
import shutil

def split_dataset(images_dir, labels_dir, output_dir):
    # 创建输出目录
    os.makedirs(f"{output_dir}/images/train", exist_ok=True)
    os.makedirs(f"{output_dir}/images/val", exist_ok=True)
    os.makedirs(f"{output_dir}/images/test", exist_ok=True)
    
    os.makedirs(f"{output_dir}/labels/train", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/val", exist_ok=True)
    os.makedirs(f"{output_dir}/labels/test", exist_ok=True)

    all_images = [f for f in os.listdir(images_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(all_images)

    train_ratio = 0.8
    val_ratio = 0.15

    train_split = int(len(all_images) * train_ratio)
    val_split = train_split + int(len(all_images) * val_ratio)

    train_files = all_images[:train_split]
    val_files = all_images[train_split:val_split]
    test_files = all_images[val_split:]

    def copy_files(files, src_img, src_lbl, dst_img, dst_lbl):
        for file in files:
            base_name = os.path.splitext(file)[0]
            shutil.copy(os.path.join(src_img, file), os.path.join(dst_img, file))
            label_file = base_name + ".txt"
            if os.path.exists(os.path.join(src_lbl, label_file)):
                shutil.copy(os.path.join(src_lbl, label_file), os.path.join(dst_lbl, label_file))

    copy_files(train_files, images_dir, labels_dir, f"{output_dir}/images/train", f"{output_dir}/labels/train")
    copy_files(val_files, images_dir, labels_dir, f"{output_dir}/images/val", f"{output_dir}/labels/val")
    copy_files(test_files, images_dir, labels_dir, f"{output_dir}/images/test", f"{output_dir}/labels/test")

# 使用示例
split_dataset("transmission_tower_dataset/defect_detection/images", "transmission_tower_dataset/defect_detection/labels", "dataset")
```

### 五、创建 `data.yaml` 文件

在项目根目录下创建 `data.yaml`：

```yaml
train: ./dataset/images/train
val: ./dataset/images/val
test: ./dataset/images/test

nc: 2  # 总共2个类别
names: ['rust', 'tilt']
```

### 六、模型训练

使用YOLOv8开始训练：

```bash
yolo task=detect mode=train model=yolov8s.pt data=data.yaml epochs=100 imgsz=1280 batch=8 workers=4
```

注意：因为图像分辨率为5472x3078，较大的输入尺寸可能会提高精度，但会增加计算成本。你可以根据自己的硬件条件调整`imgsz`和`batch`大小。

### 七、性能评估

训练完成后，对验证集进行评估：

```bash
yolo task=detect mode=val model=runs/detect/train/weights/best.pt data=data.yaml
```

这将输出模型的精度指标，如mAP@0.5, mAP@0.5:0.95等。

### 八、推理与部署

#### 单图推理

```python
from ultralytics import YOLO
import cv2
from PIL import Image

model = YOLO('runs/detect/train/weights/best.pt')
results = model('path/to/image.jpg')

for r in results:
    im_array = r.plot()
    im = Image.fromarray(im_array[..., ::-1])  # 转换颜色通道顺序
    im.show()  # 显示结果
```

#### 视频或摄像头实时检测

```python
def detect_video(video_path=0):  # 默认使用摄像头
    cap = cv2.VideoCapture(video_path)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        annotated_frame = results[0].plot()
        cv2.imshow("Transmission Tower Defect Detection", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):  # 按 q 键退出
            break
    cap.release()
    cv2.destroyAllWindows()

# 使用示例
detect_video()  # 使用摄像头
# 或者指定视频路径
# detect_video('path/to/video.mp4')
```

### 九、模型导出

为了便于部署，可以将模型导出为不同格式：

#### 导出为 ONNX

```bash
yolo export model=best.pt format=onnx
```

#### 导出为 TensorRT（NVIDIA设备）

```bash
yolo export model=best.pt format=engine device=0
```

#### 导出为 OpenVINO（Intel设备）

```bash
yolo export model=best.pt format=openvino
```

以上文字及代码仅供参考学习。
