# B2 SimLingo：编译器接线修复后的续跑

原包原生描述路径已完成64帧核对，优化路径在Triton生成宿主launcher时失败：继承的Conda C编译器找不到Python.h引用的crypt.h。CPU最小复现保留在baseline_remaining_20261111/compiler_diagnosis.json；同一个源文件和Python头目录，Conda编译器失败、/usr/bin/gcc成功。机器存在该头文件，没有改变Python、CUDA、Triton、模型或核验器。

本续跑仅将CC固定为/usr/bin/gcc、CXX固定为/usr/bin/g++，使用原包冻结的SimLingo worker与依赖。待B2/B3原队列结束后串行开始；新目录保存全部记录，原失败和70.02秒原生结果保留。按照原协议重新完成五块×两模式×三路径，块内轮换，原生也使用同一新环境；旧块不拼进新配对结果。

执行门、64输入、50ms周期、描述/直接模式和缓存隔离均不改变。启动前重新核对worker依赖SHA。原SimLingo两次进程共108.03秒计入该模型3600秒预算，续跑最多3491秒，同时受总GPU六小时及接线修复预留60分钟约束。任何新的执行门失败、异常或超时停止本续跑，不再自动改环境或阈值。
