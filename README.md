# AutoRobotSystem
Auto Robot System Repository

## 快速开始:uv 开发工作流

本项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本、虚拟环境与依赖。

### 1. 安装 uv

```powershell
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

验证安装:

```bash
uv --version
```

### 2. 克隆仓库并同步环境

```bash
git clone https://github.com/66DaShunEmbedded/AutoRobotSystem_CV/
cd AutoRobotSystem_CV
git switch dev
uv sync
```

`uv sync` 会自动:
- 下载并使用 `pyproject.toml` / `.python-version` 指定的 Python 版本
- 创建 `.venv` 虚拟环境
- 按 `uv.lock` 安装精确版本的依赖

### 3. 运行代码

无需手动激活虚拟环境:

```bash
uv run python -m cv        # 运行摄像头检测程序
uv run pytest              # 运行测试
```

也可手动激活环境:

```powershell
.venv\Scripts\activate     # Windows
```

```bash
source .venv/bin/activate  # Linux / macOS
```

### 4. 构建 Windows 可执行文件

在 Windows 上运行以下命令，PyInstaller 会自动安装构建依赖并生成单文件程序:

```powershell
.\build.ps1
```

生成的程序位于 `dist\AutoRobotSystem.exe`。运行程序需要连接摄像头；检测稳定后还会向 `COM3` 串口发送数据。

### 5. 管理依赖

```bash
uv add <package>           # 添加运行依赖
uv add --dev <package>     # 添加开发依赖
uv remove <package>        # 移除依赖
uv lock --upgrade          # 升级锁文件中的依赖
```

> 修改依赖后,请将 `pyproject.toml` 和 `uv.lock` 一并提交。

### 6. 常用命令

| 命令 | 说明 |
| --- | --- |
| `uv sync` | 同步环境与依赖 |
| `uv run <cmd>` | 在项目环境中运行命令 |
| `uv add <pkg>` | 添加依赖 |
| `uv python install 3.x` | 安装指定 Python 版本 |
| `uv tree` | 查看依赖树 |

### 7. 推荐开发流程

1. 拉取最新代码:`git pull`
2. 同步环境:`uv sync`
3. 创建分支并开发
4. 运行测试:`uv run pytest`
5. 如有依赖变更,提交 `pyproject.toml` 与 `uv.lock`
6. 提交 PR

### 常见问题

- **依赖不一致**:重新执行 `uv sync`。
- **环境损坏**:删除 `.venv` 后重新执行 `uv sync`。
- **下载慢**:可配置镜像,如 `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`。

