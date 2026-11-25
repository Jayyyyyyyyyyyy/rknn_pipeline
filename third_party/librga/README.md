# 放置 librga 预编译库与头文件

本 demo 使用 librga v1.10.0 的预编译库（官方仓库直接提供，无需自己编译）。

## 操作

从 librga 仓库把文件拷到这里：

```bash
# 假设 librga 仓库 clone 在 ~/librga（git clone --depth 1 https://github.com/airockchip/librga.git）
cp ~/librga/include/*                third_party/librga/include/
cp ~/librga/libs/Linux/gcc-aarch64/librga.so third_party/librga/lib/
cp ~/librga/libs/Linux/gcc-aarch64/librga.a  third_party/librga/lib/   # 可选(静态库)
```

完成后结构：

```
third_party/librga/
├── include/
│   ├── im2d.h  im2d.hpp  rga.h  RgaUtils.h  im2d_*.h ...
└── lib/
    ├── librga.so
    └── librga.a        (可选)
```

之后在项目根目录直接 `make` 即可——Makefile 检测到 `lib/librga.so` 会自动使用，
并把 rpath 写进二进制（运行时自动到本项目 lib 目录找库，不需要 LD_LIBRARY_PATH）。

如果 librga 装在系统目录（如 /usr/include/librga），删掉整个 `third_party/librga/` 目录即可，
Makefile 会回退到 pkg-config / 系统路径。
