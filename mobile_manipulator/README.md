# RANGER AIR · NOVA5 · AG-105-145 移动机械臂

[查看整车与裸底盘](../output/ranger-air.png) · [内嵌式工具舱](../output/ranger-tool-bay-rear.png)

在 Isaac Sim 6.2 中打开 `ranger_cleaner.usda` 可单独查看带升降柱、银灰车壳、工具架和管路的清洁整车。通过 `../start.py` 进入平台后，选择公厕清洁可以运行任务。单独查看场景引用项目内的设备图层，复制时需要保留两个目录的相对位置。

在 Isaac Sim 6.2 中用 **File → Open** 打开同目录的 `inspection.usda`。选中 `/World/Robot`，鼠标移到视窗，按 **F** 居中。场景自带地面、灯光和总览相机，按 **Play** 后机器人停在初始姿态等待指令。

在 `digital_platform` 目录运行下面的命令，可以看到底盘前进、原地左转、停车，随后机械臂调整姿态、夹爪开合、机械臂收回。动作完成后窗口暂停，可继续查看模型。

```bash
./isaac-sim-6.2.0/python.sh ./mobile_manipulator/demo.py
```

## 在任务场景中复用

将 `ranger_robot.usda` 作为固定安装版的 USD Reference 加到工位场景，保留同目录的 `robot.usda` 和 `assets/`。旧轮趣版仍可通过 `inspection_contact_comparison.usda` 查看。模型使用米，地面为 Z=0，车头朝 +X，左侧为 +Y。在水平地面上可以让整车初始离地 3 mm，按 Play 后自然落稳。搭建多个任务区时，场景中保留一套整机，分别为清洁、沏茶、分类工位设置停车点和操作对象。

下表路径相对于整机根节点，在示例场景中是 `/World/Robot`。

| 功能 | 路径或控制方式 |
| --- | --- |
| 整机 PhysX 关节系统、底盘位姿 | `Base/chassis` |
| 底盘行驶 | `Base/joints/steer_<轮位>_joint` 控制舵角，`drive_<轮位>_joint` 控制滚动速度。轮位依次为 front_left、front_right、rear_left、rear_right。 |
| 机械臂六轴 | `Arm/Joints/joint1` 至 `joint6`，按顺序给出目标角。USD Drive 面板用度，示例脚本中的 PhysX 张量接口用弧度。 |
| 夹爪 | `Arm/Joints/gripper_finger1_joint` 为主动关节，另外 7 个关节按机构比例随动。标称 145 mm 全开约 −35.64°，闭合为 0°。 |
| 工具定位 | `Arm/Link6/Flange` 是法兰，`Arm/Link6/TCP` 记录实机 40 mm 开口的标定参考。仿真抓取取两个 `Arm/gripper_finger{1,2}_finger_tip_link/PadCenter` 的世界坐标中点。两点分别位于 CAD 夹持面的宽度中心和 33 mm 夹持段的长度中点。 |

## 模型来源与暂定参数

底盘根据[松灵 RANGER AIR 产品参数](https://www.agilex.ai/products/ranger-air-embodied-ai-humanoid-mobile-platform)搭建。名义尺寸 552 × 500 × 250 mm，轴距 388 mm，轮距 338 mm，底盘质量 53 kg，最高车速 1.5 m/s。80 kg 额定载荷仅作规格记录。轮胎半径 78 mm、球形轮地接触、舵角限位、轮组结构、驱动增益、惯量和内部结构采用仿真假设，未模拟后桥摆动。项目不含厂家原始 CAD。

`build_ranger.py` 生成 `assets/ranger_air.usdc`。固定版使用 `mount=fixed`，清洁版使用 `mount=recessedLift`，通过跨轨支架给升降柱预留直径 168 mm 的下沉空间。后者假设底盘内部可重新布置。采购前需向厂家确认可用空间、安装孔、连接强度和改装可行性。机械臂轴线位于轮组几何中心前方 50 mm，左右居中。固定版过渡板上表面高 246 mm，清洁版行驶和换工具时臂座分别高 496 和 596 mm。

`swerve.py` 把车体平动和偏航转换为四个轮组的舵角及轮速，转向到位前限制牵引力。公厕作业采用轮轴位置保持，车身可受力倾斜。柜体、水箱内液体及相机等附属件尚未按实物单独称重，平地仿真结果不能证明实机抗倾覆能力。

车头预览相机位于 `Base/chassis/FrontRGB`，镜头位置取自底盘 CAD 相机外壳的中央窗口，光轴朝车头。水平视场按展示需求设为约 70°，尚未用实车内参标定。原底部扫描器保留为外观件。新增的 `Base/chassis/Perception` 包含前后 JT128 仿真头、四个侧向测距头和 IMU 标记，扫描由任务平台驱动，详见[点云和避障](../task_hall/README.md#3d-雷达与动态避障)。

清洁车前雷达中心离地 380 mm，后雷达中心离地 330 mm、向车体左侧偏 120 mm。顶部斜盖固定在车身，内护套跟随升降柱，工具仍可从上方取放。底盘在原 53 kg 上计入两部雷达共 0.53 kg、侧向传感器估算 0.08 kg，清洁车另计盖板估算 0.65 kg。显示模型和碰撞形状为仿真近似。用项目内支持 USD 和 SciPy 的 Python 运行 `task_hall/build_ranger_sensors.py` 可重新生成 `mobile_manipulator/assets/ranger_sensors.usdc` 和 `task_hall/assets/ranger_cover.usdc`。

NOVA5 和 AG-105-145 沿用现有机械臂工程的网格、关节轴及夹爪联动关系。夹爪与法兰同轴，沿法兰局部 +Z 安装 10 毫米，转接板外径 54 毫米。转接板尺寸取自实机工程工作台的名义模型，40 毫米开口的标定参考点仍独立记录在法兰下。机械臂各杆质量与惯量按原仿真分布等比调整至总重 14 kg，夹爪合计约 1.3 kg。初始六轴角度为 `[0, 50, −125, −19, 85, 0]°`，空闲时夹爪闭合，主动关节为 0°。

`assets/nova5_ag105.usdc` 的 `/Arm/Joints/joint1` 至 `joint6` 各自设有 100°/s 的 PhysX 关节速度上限。根节点的 `robot:maxTcpSpeed` 保存工具中心点的标称最大线速度 2 m/s，任务控制器据此限制轨迹指令。面板上的机械臂速度以动作时间倍率调节。[越疆 NOVA5 产品规格](https://www.dobot-robots.com/products/nova-series/nova5.html)

大寰 AG-105-145 的标称开合行程为 145 毫米，全开和全闭各 0.9 秒。模型将 35.64° 的标称主动关节行程除以 0.9 秒，得到 **39.6°/秒**的 PhysX 等效限速，开合轨迹也遵守同一上限。这个换算使用全行程时间作为仿真校准依据。[大寰官方规格](https://www.dh-robotics.com/product/ag)

## 腕部 Berxel iHawk100R

[腕部装配近照](../task_hall/screenshots/wrist_camera_mount.png) · [仿真分拣画面](../task_hall/screenshots/ihawk100r_sorting.png)

三个场景共用 `assets/ihawk100r.usdc`。相机位于 `Arm/gripper_base_link/SortingRGBD`。机身、前窗和 RGB 镜头来自真机工程的三份 iHawk100R CAD 网格。机身名义尺寸为 90 × 25 × 25 mm。支架按真机工作台中的两块示意板连接到机身背面，安装尺寸和镜头光心的轴向深度仍有近似。碰撞体采用真机工程的 91 × 26 × 35 mm 避让包围盒，中心在 RGB 光学系的 (10, 0, −12.5) mm。两块支架也参加 PhysX 和 MoveIt 的碰撞检查。

本次同步使用 `robotic_arm/datas/config/model_handeye.json` 选中的 2026-12-14 合并标定 `park_train23_validation11`。RGB 光心相对 Link6 法兰为 (−4.852, −91.814, 75.443) mm。夹爪基座相对法兰沿 Z 正向偏移 10 mm，不能把上述数值直接填入相机的局部平移。标定质量检查通过，实物验证尚未完成。同步只读取真机工程的显示配置，不改变真机控制参数或验证状态。

腕部预览和 RGB-D 分拣从相机属性读取 640 × 400 的图像尺寸。仿真按同一标定的焦距和主点设置针孔投影，使用渲染器返回的投影矩阵进行深度反投影。原始畸变系数保存在相机元数据中，仿真不额外模拟镜头畸变、深度误差和配准误差。

各工位采用同一收臂姿态，为相机留出桌沿和柜体间隙。

将来的标定更新可以在 `digital_platform` 目录运行以下命令。第一条重新生成相机资产，第二条只读检查三个场景的安装姿态、投影与碰撞体。重新打开平台即可加载更新。运行已生成的仿真场景无需真机工程。

```bash
bash mobile_manipulator/sync_wrist_camera.sh
bash mobile_manipulator/sync_wrist_camera.sh --check
```
