# Third-party backup and restore

本目录保留 `tvsim_core` 自有的 adapter、配置、构建脚本、实验结果和补丁。根目录
`.gitignore` 排除了可重新获取的上游仓库及编译产物；`patches/` 保存当前
工作区中尚未提交给上游的本地修改。`cudd_build_tree/` 是此前根目录 CUDD 配置和构建残留的集中隔离区，不作为项目源码入口。SCALE-Sim v2.0.2 按根 README 安装到 `.tools/tvsim-env`，不污染系统 Python。

## 恢复带本地修改的依赖

以下命令在仓库根目录执行。先 checkout 记录的基础 commit，再应用对应补丁，
不要直接在最新上游代码上应用。

### LLMCompass

```bash
git clone --branch ISCA_AE \
  https://github.com/PrincetonUniversity/LLMCompass.git \
  third_party/llmcompass/LLMCompass
git -C third_party/llmcompass/LLMCompass \
  checkout 62321b1ee28ddbdba8a2eb7475d7caa30f75e8be
git apply --directory=third_party/llmcompass/LLMCompass \
  third_party/patches/llmcompass-*.patch
```

### Ramulator 2

```bash
git clone https://github.com/CMU-SAFARI/ramulator2.git \
  third_party/ramulator/ramulator2
git -C third_party/ramulator/ramulator2 \
  checkout 99a0e1e87a9321587492fef5b0bd6197928f8d68
git apply --directory=third_party/ramulator/ramulator2 \
  third_party/patches/ramulator2-*.patch
```

### Timeloop

```bash
git clone https://github.com/NVlabs/timeloop.git \
  third_party/timeloop/timeloop
git -C third_party/timeloop/timeloop \
  checkout 32370826fdf1aa3c8deb0c93e6b2a2fc7cf053aa
git apply --directory=third_party/timeloop/timeloop \
  third_party/patches/timeloop-*.patch
```

## 其他依赖

- ASAP7、OpenSTA 和 CUDD：按 `asap7/README.md` 与 `asap7/manifest.json`
  恢复固定版本。
- HotSpot：按 `hotspot/README.md` 恢复；`hotspot/runs/` 是可重建的中间文件，
  不属于冻结证据。
- CACTI 的 7nm 修改已经保存在
  `model_validation/cacti_calibration/parameter.cc.7nm.patch` 和
  `model_validation/cacti_calibration/tech_params/7nm.dat`；Timeloop 的
  `build_cacti_accelergy.sh` 会重新应用它们，不需要重复补丁。
- Timeloop 的其他构建步骤见 `timeloop/build_deps.sh`、
  `timeloop/build_timeloop.sh` 和 `timeloop/build_cacti_accelergy.sh`。
  这些脚本中的本机 Python/pip 绝对路径在换机后需要按新环境调整。

恢复依赖后，再按 `ramulator/README.md`、`llmcompass/README.md` 和各构建脚本
重新编译。本地 `.tools/`、二进制和 Python 环境不随 Git 仓库备份。
