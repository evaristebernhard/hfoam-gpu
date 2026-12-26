# HFOAM — 单 GPU 数值仿真引擎

围绕单张 NVIDIA GPU 设计的模块化 CUDA/C++17 仿真引擎与 Python 工具链：

- **A. HFOAM Benchmark**：硬件识别、MCUPS 吞吐统计与 CPU/GPU 基准测试（`python -m hfoam bench`）。
- **B. HFOAM Flow（工业气体流动）**：STEP/STL → Gmsh v4.1 网格化、命名 Patch 边界（总压入口/静压出口/质量流量入口/无滑移壁面）、纯空气冷流、壁面力/截面探针与压降-流量批量扫参。
- **C. HFOAM Research（科研定制）**：通用 Cantera/CHEMKIN 机理代码生成、2T 热化学非平衡、OpenFOAM `polyMesh` 导入与二进制断点续算。
- **D. HFOAM Visual（科学可视化）**：基于 PyVista/VTK 的无头 4K 数值纹影、Q-Criterion 涡结构、多方案同色标对比与 MP4 导出。
- **E. HFOAM Thermal（电子散热）**：三维多材料固体导热 GPU/CPU FVM 求解器，支持局部热源、对流换热边界与热阻 $R_\theta$ 计算。

## 开源协议

PolyForm Noncommercial License 1.0.0（仅限非商业用途免费使用）。
