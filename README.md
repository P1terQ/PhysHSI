# PhysHSI

PhysHSI 是基于 Isaac Gym 的 Unitree G1 loco-manipulation 仓库。

GitHub：[P1terQ/PhysHSI](https://github.com/P1terQ/PhysHSI)

## 运行环境

- Linux
- Python 3.8
- Isaac Gym Preview 4
- PyTorch
- CUDA 11.8 环境

## 当前任务

- CarryBox
- SitDown
- LieDown
- StandUp
- StyleLoco-Dinosaur
- StyleLoco-Highknee

训练和回放入口位于 `legged_gym/scripts/`。任务数据位于 `legged_gym/resources/dataset/`。

## 已上传权重

```text
legged_gym/resources/ckpt/carrybox.pt
legged_gym/resources/ckpt/sitdown.pt
```

权重使用 Git LFS 管理。克隆后执行：

```bash
git lfs install
git lfs pull
```

回放示例：

```bash
python legged_gym/scripts/play.py --task carrybox --resume_path resources/ckpt/carrybox.pt
python legged_gym/scripts/play.py --task sitdown --resume_path resources/ckpt/sitdown.pt
```

详细安装和训练说明见本 README 后续章节。
