# N4 偏置场校正的入口变更

原生 ITK 程序入口已移除。当前重建的[结构预处理](MESH_ANATOMY_GPU.md)直接运行 [Torch N4](../../src/fnit/recon_all/n4_itk_torch_experimental.py)。

[当前重建手册](README.md) · [历史实现和对照](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/a1e66d96f56bfe487965e641d14c519974f30aba/docs/recon_all/N4_ITK_CONDA.md)
