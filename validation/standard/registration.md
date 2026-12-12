### 配准与变换

每项都可单独运行。配对前从同一被试的真实序列和影像头计算共享输入，两端均读取同一文件。下表中的原软件选项对应 Python 的同名参数或配置，完整命令由 `registration.py` 的 `build` 生成。

| 函数 | 输入、参数和原软件调用 | 比较目标 |
| --- | --- | --- |
| [FNIT_flirt](../../docs/flirt/README.md) | BOLD 均值图到 T1w，`flirt -dof 6 -cost normmi` 以归一化互信息拟合 6 个刚体参数 | T1w 网格重采样图及 FSL scaled-mm 4×4 矩阵。矩阵元素混有旋转和位移，整体误差不能直接解释为毫米 |
| [FNIT_mcflirt](../../docs/mcflirt/README.md) | BOLD 前 10 帧，`mcflirt -stages 3 -plots` 以中间帧为参考做 3 阶段校正 | 校正后的四维序列及逐帧 6 列运动参数，前三列为弧度，后三列为毫米 |
| [FNIT_fnirt](../../docs/fnirt/README.md) | BOLD 第 1 帧到第 2–10 帧均值，`fnirt --cout=... --iout=... --jout=...` 使用默认多层优化，初始矩阵为单位阵 | 保存样条系数，比较重采样图和非线性 Jacobian。仅评估同序列配准，不能据此推断跨被试或 T1w 标准化表现 |
| [FNIT_applywarp](../../docs/applywarp/README.md) | `applywarp --premat=... --warp=... --rel --interp=trilinear --datatype=float` 对 T1w 应用下述变换，三线性插值，输出 float32 | BOLD 网格上的三维强度 |
| [FNIT_convertwarp](../../docs/convertwarp/README.md) | `convertwarp --premat=... --warp1=... --rel --relout` 组合相同的矩阵与位移场 | BOLD 网格三分量相对位移，单位 mm |
| [FNIT_invwarp](../../docs/invwarp/README.md) | `invwarp --warp=... --rel` 反演 b0 到 BOLD 的场。FSL 使用原生求解器，FNIT 最多修正 30 次，容差 0.01 mm | b0 网格上的三分量相对反场，单位 mm |

后面三项固定同一组已知几何关系。按各扫描的 NIfTI affine、体素大小及轴方向，在世界坐标不变的条件下，将 T1w 到 b0 的变换保存为 FLIRT 矩阵，将 b0 到 BOLD 的变换保存为 BOLD 网格上逐体素反查 b0 的相对位移场。它们检验真实影像上的几何转换、插值、组合与求逆，位移来自头信息，未覆盖局部非线性形变。算法、命令和文献见各函数页和 [FSL FNIRT 用户指南](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fnirt/user_guide.html)。
