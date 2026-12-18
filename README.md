# تشخیص اشیا با YOLO و ROS 2 (RoboCup IranOpen)

پکیج ادراک (Perception) آماده تولید برای **ROS 2 Jazzy** جهت تشخیص بلادرنگ اشیا با استفاده از مدل‌های **YOLO** (`ultralytics`). این مخزن با تمرکز بر اجرای پایدار روی لپ‌تاپ و **Jetson Nano** طراحی شده و از فرمت‌های `.pt`، `.onnx` و TensorRT `.engine` پشتیبانی می‌کند.

> **سازگاری کامل رابط ROS 2:** این پکیج دقیقاً از همان تاپیک‌ها و پیام‌های استاندارد پکیج AprilTag / OpenCV (`sensor_msgs/Image` و `vision_msgs/Detection2DArray`) استفاده می‌کند؛ بنابراین تیم‌ها می‌توانند بدون هیچ تغییری در نودهای برنامه‌ریزی (Planning) یا کنترل، این دو ماژول را جایگزین یا به‌صورت هم‌زمان استفاده کنند.

---

## ویژگی‌های کلیدی

- **برش ناحیه مورد نظر (ROI Cropping):** محدود کردن استنتاج به بخش مفیدی از تصویر (`x_ratio` و `y_ratio`) بدون کپی اضافه در حافظه، برای کاهش نویز پس‌زمینه و افزایش سرعت.
- **فیلتر کلاس و آستانه اطمینان اختصاصی:** پشتیبانی از لیست سفید (`whitelist`) و تنظیم `conf_threshold` مجزا برای هر کلاس (`per_class_conf`).
- **حذف نویز زمانی (Temporal Debouncer):** پنجره لغزان (`window_size` و `min_hits`) برای حذف تشخیص‌های لحظه‌ای و کاذب بین فریم‌ها.
- **کیفیت سرویس بهینه (QoS):** دریافت تصویر با `BEST_EFFORT` و `depth=1` برای اتصال به درایورهای دوربین با QoS متفاوت و پردازش همیشگی جدیدترین فریم بدون صف‌شدگی (Backlog).
- **انتشار تنبل تصویر دیباگ (Lazy Debug Publishing):** رندر و انتشار تصویر خروجی فقط زمانی که `publish_debug_image` فعال باشد و حداقل یک Subscriber به تاپیک دیباگ متصل باشد (صرفه‌جویی در منابع Jetson Nano).
- **تشخیص خودکار سخت‌افزار و محافظ FP16:** انتخاب خودکار GPU (`0`) در صورت وجود CUDA و فعال‌سازی ایمن نیمه‌دقت (`half=True` / `quantize=16`) فقط روی CUDA و مدل‌های غیر ONNX.

---

## رابط ROS 2 (Topics & Messages)

| نوع | نام تاپیک | نوع پیام | QoS | توضیحات |
| :--- | :--- | :--- | :--- | :--- |
| **Subscriber** | `/camera/image_raw` | `sensor_msgs/msg/Image` | `BEST_EFFORT`, `depth=1` | تصویر خام ورودی دوربین (`bgr8`) |
| **Publisher** | `/perception/detections` | `vision_msgs/msg/Detection2DArray` | `RELIABLE`, `depth=5` | آرایه تشخیص‌ها در هر فریم (حتی در صورت خالی بودن برای پاک‌سازی اهداف قدیمی) |
| **Publisher** | `/perception/debug_image` | `sensor_msgs/msg/Image` | `RELIABLE`, `depth=5` | تصویر حاشیه‌نویسی‌شده شامل ROI، باکس‌ها، برچسب و زمان استنتاج |

---

## نصب و آماده‌سازی محیط

> **نکته حیاتی سازگاری با ROS 2 Jazzy (`cv_bridge`):** کتابخانه `cv_bridge` در ROS 2 Jazzy با NumPy 1.x کامپایل شده است. حتماً نسخه **`numpy<2.0`** و **`opencv-python<4.12`** را حفظ کنید تا از خطاهای ABI در زمان اجرا جلوگیری شود.

### ۱. نصب پیش‌نیازهای پایتون (CPU)

```bash
pip install -r requirements.txt
pip install "opencv-python<4.12"
```

### ۲. نصب نسخه CUDA (اختیاری برای GPU / لپ‌تاپ)

در صورت داشتن کارت گرافیک NVIDIA، ابتدا PyTorch سازگار با CUDA را مطابق دستورالعمل رسمی PyTorch نصب کنید و سپس سایر پکیج‌ها را با حفظ محدودیت `numpy<2.0` نصب نمایید:

```bash
pip install -r requirements.txt
```

### ۳. بررسی سلامت محیط

برای اطمینان از درستی نصب تمام وابستگی‌ها، اسکریپت تشخیصی زیر را اجرا کنید:

```bash
python3 src/yolo_perception/scripts/check_env.py
```

---

## شروع سریع (Quick Start)

### بیلد پکیج در Workspace

```bash
colcon build --packages-select yolo_perception
source install/setup.bash
```

### اجرا با دوربین زنده (Live Camera)

در حالت پیش‌فرض، نود به تاپیک `/camera/image_raw` متصل می‌شود:

```bash
ros2 launch yolo_perception yolo_perception.launch.py
```

### اجرا با وب‌کم (`source:=0`)

```bash
ros2 launch yolo_perception yolo_perception.launch.py use_video_source:=true source:=0 fps:=15.0
```

### اجرا با فایل ویدیو یا تصویر ثابت

```bash
ros2 launch yolo_perception yolo_perception.launch.py use_video_source:=true source:=/path/to/video.mp4 fps:=30.0
```

### تغییر وزن مدل یا غیرفعال‌سازی تصویر دیباگ

```bash
ros2 launch yolo_perception yolo_perception.launch.py model_path:=yolov8s.pt debug:=false
```

---

## ابزارهای خط فرمان (Utility Scripts)

تمام اسکریپت‌ها بدون نیاز به اجرای نودهای ROS 2 نیز قابل استفاده هستند:

- **بررسی محیط و CUDA:**
  ```bash
  python3 src/yolo_perception/scripts/check_env.py
  ```

- **تست دود (Smoke Test) روی یک تصویر بدون رابط گرافیکی:**
  ```bash
  python3 src/yolo_perception/scripts/test_detector.py path/to/image.jpg --save debug_out.jpg
  ```

- **بنچمارک سرعت (Latency & FPS):**
  ```bash
  python3 src/yolo_perception/scripts/benchmark_fps.py --warmup 5 --iters 50
  ```

- **خروجی گرفتن به فرمت ONNX استاتیک و تبدیل به TensorRT در Jetson Nano:**
  ```bash
  python3 src/yolo_perception/scripts/export_model.py --model yolov8n.pt --imgsz 416 --opset 12
  ```
  پس از انتقال فایل `.onnx` به Jetson Nano، موتور بهینه FP16 را با `trtexec` بسازید (فلگ‌های حافظه را با `trtexec --help` روی نسخه JetPack خود بررسی کنید):
  ```bash
  trtexec --onnx=yolov8n.onnx --saveEngine=yolov8n.engine --fp16
  ```

---

## چک‌لیست آموزش مدل اختصاصی (RoboCup IranOpen)

برای تشخیص علائم، موانع یا اشیای اختصاصی مسابقات:

1. **جمع‌آوری و برچسب‌گذاری داده:** تصاویر محیط واقعی مسابقه (نورپردازی و زوایای مختلف) را جمع‌آوری و با فرمت YOLO برچسب‌گذاری کنید.
2. **آموزش مدل سبک:** از مدل‌های سبک مانند `yolov8n.pt` یا `yolo11n.pt` با اندازه ورودی `imgsz=416` استفاده کنید.
3. **به‌روزرسانی پیکربندی:** مسیر فایل وزن جدید (`.pt`، `.onnx` یا `.engine`) و تنظیمات فیلتر کلاس را در [`src/yolo_perception/config/params.yaml`](src/yolo_perception/config/params.yaml) وارد کنید:

```yaml
model:
  path: "custom_iranopen.engine"
  imgsz: 416
  device: "auto"

class_filter:
  enabled: true
  whitelist: ["stop_sign", "cone", "victim"]
  per_class_conf:
    cone: 0.35
```

---

## اجرای تست‌های واحد (Unit Tests)

تست‌های آفلاین با شبیه‌سازی مدل (بدون نیاز به دانلود وزن یا اجرای ROS 2) از طریق `pytest` اجرا می‌شوند:

```bash
PYTHONPATH=src/yolo_perception pytest src/yolo_perception/test/ -v
```

---

## مجوز (License)

این پروژه تحت مجوز **MIT** منتشر شده است. برای جزئیات بیشتر فایل [LICENSE](LICENSE) را مطالعه کنید.
