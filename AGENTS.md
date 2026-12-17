# `vernier` 工程规范

## 架构与分工
- `include/rm_aim/` & `src/`：RoboMaster 自瞄框架（`hal/` 相机与 POSIX UART/USB-CDC、`perception/` 灯条/点阵解耦检测、`estimation/` 12 维 Singer 整车 EKF、`backend/` 线性 MPC 规划与位姿精修、`core/`、`debug/`）。
- `cmake/`：`FindMVS.cmake` 等构建模块；`config/example.yaml` 为脱敏配置示例。

## 核心约束
- **双平台与零重型依赖**：核心仅依赖 C++20 + CMake + OpenCV + Eigen3（禁止引入 ROS/ONNX/TensorRT）；Jetson ARM64 (`-DENABLE_CUDA=ON`) 与 x86_64 CPU SIMD/Eigen3 后端保持行为对齐。
- **协议对齐（`caliper` / `h7_framework`）**：UART 上行 43B / 下行 30B 字节级协议布局与坐标系定义严禁单方面破坏。
- **热路径内存**：在线感知与 MPC 规划（栈内存 ADMM）热路径避免多余堆分配与全图 CPU Demosaic。

## 验证与提交
- 构建与单测：`cmake -B build -DRM_AIM_BUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build --output-on-failure`。
- 提交信息遵循中文 Conventional Commits。
