# NOVA5 本地规划

规划器使用 [越疆 ROS 2 V4 配置](https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4/tree/7807ef8fb31e8f86a76cd474a4a9cddffef6eca9)，`model/` 下保留 MIT 许可、`dobot_rviz/urdf/nova5_robot.urdf`、`nova5_moveit/config/` 的 SRDF 和关节限制。使用 MoveIt 2 Humble 的 C++ 库，无需运行 move_group、ros2_control、真实控制器驱动或 ROS 网络。与越疆原厂 MovJ 的轨迹、时间并不等价。

## 试一次点动

运行 `python3 start.py`，在任务控制区展开 **MoveIt 点动**。先点 **读取当前位置**，将 X 增加 40 毫米，再点 **规划并移动**。X、Y、Z 使用场景世界坐标，夹指接触垫中点是目标点。末端到位时恢复发起移动时的夹爪朝向，途中姿态可能变化。当前姿态不同、场景中有障碍时，示例偏移可能不可行。

如果尚未下发仿真关节目标就规划失败，可直接修改坐标重试。执行后可继续点动，启动自动任务之前先点 **复位到等候区**。

在已有 `ArmMotion` 的异步仿真任务中，可以用以下代码实现同样的相对移动。程序接口使用米。

```python
point, orientation, _ = arm.geometry()
await arm.move_to(point + [0.04, 0.0, 0.0], orientation)
```

## 规划与执行

1. `bridge.py` 在仿真主线程采集当前六轴关节角、升降后的 base_link 位置、法兰到指尖偏移，以及场景中已启用的 USD 碰撞体。快照用米、弧度和 XYZW 四元数。将仿真碰撞几何的有向包围盒写入工作内存中的 URDF 和 MoveIt 环境。相机、夹爪、已确认抓持的工件、杯或清洁头随 Link6 移动。由于这些附件超出了裸法兰范围，规划时重新启用 Link6 与 Link3、Link4 之间的碰撞检查。环境包括车体、工具架、升降机构和附近工位。
2. 工作线程通过标准输入向独立的 `planner` 发送一段 JSON。规划进程不打开控制器连接。指定 XYZ 的目标先转换到当前基座坐标系，用 KDL 多起点逆解，优先选择离当前关节角近的无碰撞解。直接给定关节角的任务跳过逆解。
3. 用 MoveIt PlanningScene 检查关节限制、自碰撞和环境碰撞。先检查关节空间直达路径，受阻时由 OMPL RRTConnect 搜索并简化绕行路径。只接受完整解，按关节向量距离不超过 0.012 rad 细分并复核，再用 MoveIt 的迭代抛物线时间参数化计算时序。请求中的 `vmax` 和 `amax` 均为六元素数组，内部单位分别为 rad/s 与 rad/s²。各轴取面板、模型配置和仿真驱动的适用上限中的最小值。规划器按相邻轨迹点复核分段速度及其变化，包含起停两端，必要时统一延长轨迹时间。
4. Isaac Sim 按仿真时钟消费轨迹，保留关节、TCP 和夹爪速度限制及原任务的接触保护。停止或切换场景时不再使用待返回的轨迹。实际到位仍由 PhysX 实测，点动最终允许的位置误差为 7 毫米，角误差为 2 度。

包围盒可能高估圆柱或凹形网格的占用。碰撞检查针对每段起始快照，夹指和部件位置会在下一次规划更新。离散检查无法保证运动中新增的障碍、动态接触或运动采样间隙绝对无碰撞。该模块仅用于仿真。

## 构建和测试

当前主机已提供编译好的 `planner`、私有 `deps/` 和系统 ROS 2 Humble。依赖来自 Ubuntu 22.04 和 ROS 2 Humble 的 amd64 软件包。若在另一台 Ubuntu 22.04 上构建，先配置 ROS 2 Humble 软件源，安装以下包。已安装在系统目录的依赖可直接由构建脚本和运行时使用。

```bash
sudo apt-get install g++ libjsoncpp-dev libyaml-cpp-dev liborocos-kdl-dev ros-humble-kdl-parser ros-humble-moveit-planners-ompl ros-humble-moveit-kinematics ros-humble-moveit-ros-planning
bash build.sh
bash test.sh
```

在本目录执行测试。测试使用本工程的 Isaac Sim Python 加载两套 USD，无需 GPU 或 ROS 节点。覆盖正常轨迹、指定末端位姿、不可达目标、超限、绕障、工具与前臂自碰撞及终点被占用。运行平台从工程根目录执行 `python3 start.py`。
