# 颅骨配准与组织体积

`FNIT_sienax` 从同一网格的 T1 图和 FAST 组织部分容积图估计颅骨缩放系数，返回原始体积与校正体积。计算可分两步运行，便于单独复核组织估计或颅骨配准。该模块用于单次采集的横断面测量。上游需先生成脑图、组织分割和标准空间反向变换。

```mermaid
flowchart LR
  A[全头 T1] --> B[表面形变与颅骨搜索]
  C[同网格 T1 脑图] --> D[脑仿射配准]
  D --> E[颅骨配准]
  B --> E
  E --> F[颅骨尺度与剪切]
  D --> G[脑旋转与平移]
  F --> H[刚性细化]
  G --> H
  H --> I[三轴尺度乘积]
  J[FAST 组织部分容积图] --> K[体积积分]
  L[模板区域与逆场] --> K
  K --> M[校正后体积]
  I --> M
```

```bash
FNIT_sienax --anat "$ANATOMY_DIR" --assets "$TEMPLATES" --out "$OUTPUT_DIR"
```

参见[输入、参数、算法与参考命令](../../../docs/sienax/README.md)和[同输入真实数据验证](../../../validation/sienax/README.md)。
