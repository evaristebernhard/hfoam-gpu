cmake_minimum_required(VERSION 3.24)
project(hfoam_gpu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

option(HFOAM_BUILD_COMPRESSIBLE "Build 2D/3D compressible & reactive FVM solvers" ON)
option(HFOAM_BUILD_THERMAL      "Build 3D solid heat conduction FVM solvers" ON)

find_package(OpenMP REQUIRED)

set(HFOAM_INCLUDE_DIRS
  "${CMAKE_CURRENT_SOURCE_DIR}/core"
  "${CMAKE_CURRENT_SOURCE_DIR}/solvers/compressible"
  "${CMAKE_CURRENT_SOURCE_DIR}/solvers/thermal"
)

if(HFOAM_BUILD_COMPRESSIBLE)
  add_executable(hfoam_compressible_2d_cpu solvers/compressible/main_cpu_v4.cpp)
  target_include_directories(hfoam_compressible_2d_cpu PRIVATE ${HFOAM_INCLUDE_DIRS})
  target_compile_options(hfoam_compressible_2d_cpu PRIVATE -O3 -Wno-unknown-pragmas)
  target_link_libraries(hfoam_compressible_2d_cpu PRIVATE OpenMP::OpenMP_CXX)

  add_executable(hfoam_compressible_2d_gpu solvers/compressible/main_gpu_v4.cu)
  target_include_directories(hfoam_compressible_2d_gpu PRIVATE ${HFOAM_INCLUDE_DIRS})
  target_compile_options(hfoam_compressible_2d_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

  add_executable(hfoam_compressible_3d_cpu solvers/compressible/main_3d_unstruct_cpu.cpp)
  target_include_directories(hfoam_compressible_3d_cpu PRIVATE ${HFOAM_INCLUDE_DIRS})
  target_compile_options(hfoam_compressible_3d_cpu PRIVATE -O3 -Wno-unknown-pragmas)
  target_link_libraries(hfoam_compressible_3d_cpu PRIVATE OpenMP::OpenMP_CXX)

  add_executable(hfoam_compressible_3d_gpu solvers/compressible/main_3d_unstruct_gpu.cu)
  target_include_directories(hfoam_compressible_3d_gpu PRIVATE ${HFOAM_INCLUDE_DIRS})
  target_compile_options(hfoam_compressible_3d_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
endif()

if(HFOAM_BUILD_THERMAL)
  add_executable(hfoam_thermal_3d_cpu solvers/thermal/main_thermal_3d_cpu.cpp)
  target_include_directories(hfoam_thermal_3d_cpu PRIVATE ${HFOAM_INCLUDE_DIRS})
  target_compile_options(hfoam_thermal_3d_cpu PRIVATE -O3)
  target_link_libraries(hfoam_thermal_3d_cpu PRIVATE OpenMP::OpenMP_CXX)

  add_executable(hfoam_thermal_3d_gpu solvers/thermal/main_thermal_3d_gpu.cu)
  target_include_directories(hfoam_thermal_3d_gpu PRIVATE ${HFOAM_INCLUDE_DIRS})
  target_compile_options(hfoam_thermal_3d_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)

  add_executable(hfoam_cht_3d_gpu solvers/thermal/main_cht_3d_gpu.cu)
  target_include_directories(hfoam_cht_3d_gpu PRIVATE )
  target_compile_options(hfoam_cht_3d_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
endif()

option(HFOAM_BUILD_INCOMPRESSIBLE "Build 3D D3Q19 incompressible LBM solvers" ON)
option(HFOAM_LBM_FP32             "Compile D3Q19 LBM in FP32 for high-MLUPS benchmarking" OFF)

if(HFOAM_BUILD_INCOMPRESSIBLE)
  add_executable(hfoam_lbm_3d_cpu solvers/incompressible/main_lbm_3d_cpu.cpp)
  target_include_directories(hfoam_lbm_3d_cpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/solvers/incompressible")
  target_compile_options(hfoam_lbm_3d_cpu PRIVATE -O3)
  target_link_libraries(hfoam_lbm_3d_cpu PRIVATE OpenMP::OpenMP_CXX)

  add_executable(hfoam_lbm_3d_gpu solvers/incompressible/main_lbm_3d_gpu.cu)
    target_compile_definitions(hfoam_lbm_3d_gpu PRIVATE HFOAM_LBM_FP16S)
    add_executable(hfoam_lbm_3d_gpu_fp32 solvers/incompressible/main_lbm_3d_gpu.cu)
    target_compile_definitions(hfoam_lbm_3d_gpu_fp32 PRIVATE HFOAM_LBM_FP32)
  target_include_directories(hfoam_lbm_3d_gpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/solvers/incompressible")
  target_compile_options(hfoam_lbm_3d_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)

  if(HFOAM_LBM_FP32)
    target_compile_definitions(hfoam_lbm_3d_cpu PRIVATE HFOAM_LBM_FP32)
    target_compile_definitions(hfoam_lbm_3d_gpu PRIVATE HFOAM_LBM_FP32)
  endif()
endif()
