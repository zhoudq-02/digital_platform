# 清洁机器人数字孪生平台 v1.0.0

![NVIDIA Isaac Sim 6.2.0](https://img.shields.io/badge/Isaac_Sim-6.2.0-76B900?logo=nvidia&logoColor=white)
![OpenUSD & PhysX](https://img.shields.io/badge/OpenUSD-PhysX_120Hz_Realtime-008080)
![MoveIt 2](https://img.shields.io/badge/Motion_Planning-MoveIt_2_(C++17)-1f6feb)
![3D Perception](https://img.shields.io/badge/LiDAR_%26_RGB--D-JT128_%2B_iHawk100R-ff8c00)
![Vision Foundation Models](https://img.shields.io/badge/Segmentation-SAM_3_%7C_YOLOE--26x-8a2be2)

面向**复合移动操作清洁机器人（RANGER AIR 四轮全向底盘 + 越疆 NOVA5 六轴机械臂 + 大寰 AG-105-145 联动夹爪 + 三工位车载快换工具系统）**构建的高保真物理级数字孪生仿真与虚实映射验证平台。平台基于 **NVIDIA Isaac Sim 6.2.0 (OpenUSD + PhysX + RTX)** 打造，打通了**机电刚柔耦合建模、动态避障轨迹规划、多模态三维感知、4 mm 曲面清洁覆盖率量化评估、真机参数同步与多维人机交互（HMI）**全链路闭环。

> **快速导航**
> - 🌐 **[在线交互式 Web 展示门户 (`docs/index.html`)](docs/index.html)**（支持 GitHub / Gitee Pages 部署，浏览器零依赖交互体验 3D 清洁覆盖点云、双雷达扫描点云与隔间通行净空测算）
> - 📘 **[项目技术架构与实现效果展示方案 (`docs/SHOWCASE.md`)](docs/SHOWCASE.md)**（含六大核心技术矩阵、量化实测效果、5 分钟现场演示 SOP 与汇报视频分镜方案）
> - 📖 **[平台操作与场景详述 (`task_hall/README.md`)](task_hall/README.md)** · 🤖 **[移动机械臂整车与手眼标定 (`mobile_manipulator/README.md`)](mobile_manipulator/README.md)** · 🧠 **[MoveIt 2 本地避障规划器 (`task_hall/moveit_nova5/README.md`)](task_hall/moveit_nova5/README.md)**

---

## 一、实现效果全景速览

### 0. 本机实机仿真六幕全流程录制（Live Workstation Demo）
已在 RTX 工作站基于 `python3 start.py` 实机录制完整 **6 幕黄金演示动线**（原生 `1440×900` 高清全界面捕获，完整高清视频 **[`docs/media/live-workstation-demo.mp4`](docs/media/live-workstation-demo.mp4)**，仅 12.3 MB；打开 **[`docs/index.html#sop`](docs/index.html)** 可使用带**六幕章节一键跳转**的交互播放器观看）：

[![本机实机六幕全流程演示预览](docs/media/live-demo-preview.gif)](docs/media/live-workstation-demo.mp4)

| 章节跳转时间 | 幕次与主题 | 实机录制画面看点 |
| :---: | :--- | :--- |
| **`0:00`** | **第 1 幕：场景全景与后部检修抽屉交互** | 整体俯视/公共入口/男女厕多机位切换、双路实时相机、340 mm 水箱与集尘箱检修抽屉推拉 |
| **`0:32`** | **第 2 幕：双 3D 雷达扫描与点云导出** | 前后双禾赛 JT128 + 四向 ToF 实时 10 Hz 射线采样、高低回波栅格小地图、里程计/IMU 与 PLY 点云导出 |
| **`0:49`** | **第 3 幕：三维曲面清扫点可视化编辑** | 男厕 02 号洗手台 4 mm 蓝色计划覆盖网格、黄色工具作用圈步进、三维台面交互加点/喷水预览/撤销恢复 |
| **`1:19`** | **第 4 幕：多工位自动换工具与刚柔耦合清洁** | 坐便 01 + 洗手台 02 跨洁具连续作业、MoveIt 2 动态 OBB 避障取还三工具、18 点供水软管动态弯曲避障、绿色覆盖增长与污渍擦除 |
| **`2:35`** | **第 5 幕：SDL2 手柄综合 P 点遥操作与示教** | `Link6/TCP` 6DoF 平移+转姿合成控制、LT/RT 开合夹爪、`Y` 键切四轮全向底盘、实时高亮手柄图及 `P1/P2` 顺序示教回放 |
| **`2:56`** | **第 6 幕：开放词汇腕部视觉与多工位扩展** | 切换三区大厅加载 **SAM 3 · 文字分割**，腕部 RGB-D 实时叠加五类实例掩膜/质心/抓取短轴并自主抓取分拣入框 |

### 1. 复合清洁整车高保真数字孪生建模
集成松灵 **RANGER AIR** 四轮独立转向/驱动（4WS4WD）底盘、0–380 mm 下沉式升降柱、银灰一体防护车壳、前后双 **禾赛 JT128** 3D 激光雷达 + 四侧向 ToF 传感器、三工位橡胶凸轮扭簧快换工具架、18 控制点实时几何避障供水软管、32 mm 伸缩吸尘波纹管，以及 340 mm 行程可拖拽后部检修抽屉。

| 清洁整车与裸底盘对照 | 双 JT128 雷达与前视集成 | 内嵌式三工位快换工具舱 |
| :---: | :---: | :---: |
| ![整车与裸底盘](output/ranger-air.png) | ![前雷达与升降护罩](output/jt128-front.png) | ![内嵌式快换工具舱](output/ranger-tool-bay-rear.png) |

### 2. 公共卫生间全流程自主作业与多工位操控台
支持男女卫生间跨区自动通行与多编号队列点选，针对**坐便器、蹲便器、壁挂小便器、椭圆内嵌洗手台**自动执行 **「进站停靠 → 升降柱展开 → 工具快换锁紧 → 贴面吸尘 / 一次性刷头盘旋刷洗（含耗材回收补给） / 扇形喷水冲洗 → 收臂跨区」** 完整闭环。主界面同步渲染 RTX 主视角、腕部第一人称 RGB-D 与车头相机，并提供自由视角、自动跟随及工具架/检修近景机位。

| 卫生间多工位点选与双相机操控界面 | 公共卫生间多区域场景与洁具布局 |
| :---: | :---: |
| ![多工位编号点选界面](task_hall/screenshots/cleaning_selection.png) | ![公共卫生间多视角](task_hall/screenshots/public_restroom_views.jpg) |

### 3. 4 mm 曲面网格清洁覆盖率实测与轨迹优化闭环
平台将洁具待清洁曲面按约 **4 mm** 精度离散加权，运行时依据 PhysX 实测工具位姿实时累计覆盖率、动态擦除贴面 CC0 污渍蒙版（灰尘/抹痕/液渍/水滴），并支持在 3D 曲面上直接**点选自定义清扫路径**。

![男厕02号洗手台吸尘规划优化对比](output/vanity-coverage.png)

**单次停靠多工位 × 多工具仿真覆盖率实测数据**（离线 3D 交互点云详见 [`output/restroom-coverage.html`](output/restroom-coverage.html)）：

| 实测工位 | 外壁吸尘（预计 → 实测） | 内壁刷洗（预计 → 实测） | 内壁冲洗（预计 → 实测） | 数字孪生工程验证发现 |
| :--- | :---: | :---: | :---: | :--- |
| **坐便器 01** | 34.8% → **35.1%** *(座圈 **98.6%**)* | 75.1% → **75.1%** | 96.1% → **96.7%** | 座圈往返贴合充分；刷头/水枪入腔避障无干涉 |
| **蹲便器 02** | 62.5% → **62.6%** | 96.9% → **97.0%** | 100.0% → **100.0%** | 量化前雷达离地间隙对低位外壁下探的物理边界 |
| **小便池 01** | 7.4% → **7.7%** | 87.6% → **87.5%** | 99.2% → **99.1%** | 暴露隔板间距对 200 mm 宽吸头转姿的结构约束 |
| **洗手台 02** | 台面 **69.85% → 97.91%** *(盆沿 **4.0% → 100.0%**)* | — *(免刷洗工序)* | 盆内盘旋冲洗全覆盖 | 沿盆口外 2 mm 绕行与龙头分侧避让显著消除盲区 |

> 九组「规划覆盖率 vs PhysX 物理跟踪实测覆盖率」偏差均 **≤ 0.6%**，验证了底层姿态闭环跟踪与物理接触模型的高一致性。

### 4. 多模态视觉分割、3D 雷达避障与多维人机交互
- **开放词汇腕部视觉与五类分拣**：同步真机 `Berxel iHawk100R` 手眼标定内外参与 CAD 碰撞盒，支持一键切换实机训练权重 `Categorization&Picking.pt`、`YOLO26x-seg`、`YOLOE-26x`（文本提示/开放词表）与 `SAM 3`，实时叠加实例掩膜、质心与抓取短轴。
- **SDL2 手柄 6DoF 控制与示教回放**：支持基于 `Link6/TCP` 的**综合 P 点平移+转姿合成限速模式**与**全向底盘模式**一键切换，提供 90 ms 级按键、扳机行程与摇杆死区可视化反馈面板，并支持多站点姿态记录与 MoveIt 顺序示教回放。

| 腕部 SAM 3 / YOLOE 实时分割与分拣操控 | iHawk100R 腕部装配模型 | SDL2 手柄实时可视化反馈 |
| :---: | :---: | :---: |
| ![腕部视觉分割界面](task_hall/screenshots/wrist_model_selection.png) | ![腕部相机安装](task_hall/screenshots/wrist_camera_mount.png) | ![手柄可视化反馈](output/gamepad-feedback.png) |

---

## 二、系统总体技术架构

```mermaid
flowchart TB
    subgraph HMI["人机交互与可视化评估层 (HMI & Analytics)"]
        UI["定制操控台 UI (platform_ui / task_panel)<br/>多机位切换 · 队列调度 · 1.0x 实时倍率监控"]
        PAD["SDL2 手柄实时遥操作 (pad_control)<br/>综合 P 点 6DoF 合成限速 · 底盘全向驱动"]
        EDIT["交互式清扫点编辑器 & 顺序示教器<br/>3D 曲面点选增删 · 4mm 网格覆盖率与污渍擦除"]
        HTML["零依赖离线 3D Web 成果导出<br/>曲面覆盖点云 · 雷达 PLY 点云 · 隔间净空测算"]
    end

    subgraph BRAIN["规划控制与虚实映射层 (Planning & Sim-to-Real)"]
        MOVEIT["独立 C++ MoveIt 2 规划进程 (moveit_nova5)<br/>USD 动态 OBB 提取 · KDL 多起点逆解 · RRTConnect · IPTP"]
        CART["接触作业笛卡尔伺服 & 4WS4WD 舵轮解算<br/>贴面法向插值纠偏 · 工具插拔锁扣 · swerve 牵引限幅"]
        DOBOT["越疆 NOVA5 V4 虚拟控制器桥接 (dobot_movj)<br/>TCP 29999/30004 MovJ 指令同步与 QTarget 重采样回放"]
        SYNC["真机参数同步接口<br/>model_handeye.json 手眼标定 · gamepad.json 速度偏好"]
    end

    subgraph PERC["多模态感知仿真层 (Multimodal Perception)"]
        LIDAR["双禾赛 JT128 + 四向 ToF 射线感知 (rover_scan)<br/>10Hz PhysX 采样 · 高低回波小地图 · 三级预测净空避障"]
        VISION["腕部 iHawk100R RGB-D 独立推理进程 (wrist_models)<br/>实机五类权重 · YOLO26x · YOLOE-26x · SAM 3 开放词汇分割"]
    end

    subgraph SIM["OpenUSD & Isaac Sim 6.2.0 物理数字孪生底座"]
        USD["模块化 OpenUSD 场景资产<br/>restroom.usda 公厕 · three_zones.usda 三区大厅 · ranger_cleaner.usda"]
        PHYSX["PhysX 120Hz 自适应步进 + 动态柔性管线几何避障<br/>全连杆/工具碰撞监控 · 橡胶凸轮扭簧快换座 · 18点球体扫掠软管"]
    end

    HMI --> BRAIN
    PERC --> BRAIN
    BRAIN --> SIM
    SIM --> PERC
    SIM --> HMI
```

---

## 三、工程目录结构

```text
digital_platform/
├── start.py / start.sh             # 数字孪生平台主启动入口（默认加载公共卫生间清洁场景）
├── edit_scene.py                   # 公厕场景完整 Isaac Sim 编辑器入口
├── install_shortcuts.py            # 注册 Ubuntu 系统桌面应用菜单快捷方式
├── README.md                       # 工程主页总览（本文件）
├── docs/
│   ├── index.html                  # 交互式 Web 展示门户（兼容 GitHub / Gitee Pages）
│   ├── SHOWCASE.md                 # 项目技术架构与实现效果完整展示方案
│   └── demos/                      # 门户内嵌的离线 3D 覆盖点云、双雷达点云与净空交互页
├── mobile_manipulator/             # RANGER AIR + NOVA5 + AG-105-145 移动机械臂整车资产包
│   ├── ranger_cleaner.usda         # 带升降柱、一体车壳、快换工具舱与管路的清洁整车模型
│   ├── ranger_robot.usda           # 固定安装版移动机械臂通用模型
│   ├── build_ranger.py / swerve.py # 底盘参数化 USD 构建脚本与四轮独立转向运动学解算
│   ├── sync_wrist_camera.py        # 从真机标定文件同步腕部 iHawk100R 姿态、内参与碰撞盒
│   └── assets/                     # 底盘、机械臂、传感器与外壳二进制 USD 资产
├── task_hall/                      # 核心业务场景、规划控制、感知与操控台 UI
│   ├── restroom.usda               # 公共卫生间数字孪生场景（门厅 + 男厕 + 女厕）
│   ├── three_zones.usda            # 三工位综合大厅场景（模拟清洁 + 五类视觉分拣 + 沏茶）
│   ├── task_panel.py / platform_ui.py  # 操控台主界面、多相机视图与任务状态机
│   ├── restroom_*.py / cleaning_*.py   # 洁具路线生成、工具快换、软管避障、4mm 覆盖率与点位编辑
│   ├── rover_scan.py / scan_panel.py   # 双 JT128 3D 雷达 + 四向 ToF 实时扫描与动态避障控制
│   ├── pad_*.py / teaching.py      # SDL2 手柄 6DoF 控制、可视化面板与多点顺序示教回放
│   ├── dobot_movj.py               # 越疆 NOVA5 V4 虚拟控制器 TCP MovJ 轨迹采集与回放
│   ├── wrist_models/               # 腕部相机多模型（SAM 3 / YOLOE / YOLO）独立进程推理桥接
│   ├── moveit_nova5/               # 基于 MoveIt 2 Humble C++ 的独立动态 OBB 避障运动规划器
│   ├── screenshots/                # 平台实机仿真运行高清截图库
│   └── tests/                      # 11 组核心算法与协议离线单元测试套件
└── output/                         # 离线 3D 交互 HTML 报告、PLY 点云样本与整车高清渲染图
```

---

## 四、环境依赖与快速启动

### 1. 运行环境要求
- **操作系统**：Ubuntu 22.04 LTS (`x86_64`)，配备支持 RTX 渲染的 NVIDIA GPU 与驱动。
- **仿真引擎**：将 **NVIDIA Isaac Sim 6.2.0** 放置或软链接至工程根目录 `./isaac-sim-6.2.0/`（因体积约 26 GB，已通过 `.gitignore` 排除在 Git 仓库之外）。
- **运动规划依赖**：Ubuntu 22.04 系统安装 ROS 2 Humble 的 MoveIt 2 / OMPL / KDL C++ 运行库（详见 [`task_hall/moveit_nova5/README.md`](task_hall/moveit_nova5/README.md) 进行本地一键编译 `bash build.sh`）。
- **可选视觉分割环境**：若需运行腕部深度学习实例分割，可将模型权重（`Categorization&Picking.pt`、`yolo26x-seg.pt`、`yoloe-26x-seg*.pt`、`sam3.pt`）放入 `./model/`，并通过环境变量 `DIGITAL_VISION_PYTHON` 指定推理 Python 解释器路径（未配置时仍可直接运行场景规则演示与全部清洁仿真功能）。

### 2. 常用启动与测试命令

```bash
# 1. 启动清洁机器人数字孪生平台（默认 1.0x 实时倍率 + 本地 MoveIt 2 规划）
python3 start.py

# 2. 打开公厕场景完整 Isaac Sim 编辑器（调整工位、碰撞体或查看 three_zones.usda）
python3 edit_scene.py

# 3. 单独运行移动机械臂底盘全向行驶与六轴展收臂基础演示
./isaac-sim-6.2.0/python.sh ./mobile_manipulator/demo.py

# 4. 切换不同关节规划后端（固定帧模式 / 本地插值 / 隔离本机越疆 V4 虚拟控制器）
DIGITAL_REALTIME=0 python3 start.py
DIGITAL_MOVJ=local python3 start.py
DIGITAL_MOVJ=dobot-virtual python3 start.py

# 5. 运行离线自动化单元测试（无需连接真机控制器，覆盖路线、覆盖率、软管、雷达、手柄与 MoveIt 规划）
./isaac-sim-6.2.0/python.sh -B -m unittest discover -s task_hall/tests
bash task_hall/moveit_nova5/test.sh
```

### 3. 免仿真环境快速预览（零依赖）
无需安装 Isaac Sim 或 GPU，直接在任意浏览器打开 [`docs/index.html`](docs/index.html)（或克隆仓库后双击打开、或启用仓库的 **GitHub / Gitee Pages** 服务指向 `docs/` 目录），即可在线交互体验项目的完整技术架构、高清图集与 4 套三维实测沙盘。
