# -*- coding: utf-8 -*-
"""
工业设备智能运维平台 — 启动器

自动检查环境、安装依赖、配置 Streamlit 并启动应用。

用法:
    python launcher.py
    或双击 run.bat
"""

import os
import sys
import subprocess
import platform


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)


def print_step(msg):
    """打印步骤信息"""
    print(f"\n{'=' * 60}")
    print(f"  {msg}")
    print(f"{'=' * 60}")


def check_python():
    """检查 Python 版本"""
    print_step("Step 1/5: 检查 Python 环境")
    v = sys.version_info
    print(f"  Python {v.major}.{v.minor}.{v.micro} ({sys.executable})")
    if v.major < 3 or (v.major == 3 and v.minor < 10):
        print("  [ERR] 需要 Python 3.10 或更高版本！")
        return False
    print("  [OK] Python 版本满足要求")
    return True


def install_dependencies():
    """安装缺失的依赖"""
    print_step("Step 2/5: 检查并安装依赖")

    import importlib.util

    required = {
        'torch': 'torch>=2.6.0',
        'streamlit': 'streamlit>=1.38.0',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'scipy': 'scipy',
        'scikit-learn': 'scikit-learn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'openpyxl': 'openpyxl',
    }

    missing = []
    for module, pip_name in required.items():
        spec = importlib.util.find_spec(module.replace('-', '_'))
        if spec is None:
            if module == 'torch':
                print(f"  [WARN] PyTorch 未安装")
                missing.append('torch>=2.6.0')
            else:
                print(f"  [WARN] {module} 未安装")
                missing.append(pip_name)

    if not missing:
        print("  [OK] 所有依赖已安装")
        return True

    print(f"  正在安装 {len(missing)} 个缺失的依赖...")
    print(f"  使用清华镜像源加速下载")

    # 尝试从清华源安装
    for pkg in missing:
        print(f"  安装 {pkg}...")
        try:
            if 'torch' in pkg:
                # PyTorch: 从清华源安装（CPU版，RTX 5060需PyTorch 2.7+才支持CUDA）
                subprocess.check_call([
                    sys.executable, '-m', 'pip', 'install', pkg,
                    '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple',
                    '--trusted-host', 'pypi.tuna.tsinghua.edu.cn',
                ])
            else:
                subprocess.check_call([
                    sys.executable, '-m', 'pip', 'install', pkg,
                    '-i', 'https://pypi.tuna.tsinghua.edu.cn/simple',
                ])
        except subprocess.CalledProcessError:
            print(f"  [WARN] {pkg} 安装失败，尝试备用源...")
            try:
                subprocess.check_call([
                    sys.executable, '-m', 'pip', 'install', pkg,
                ])
            except subprocess.CalledProcessError:
                print(f"  [ERR] {pkg} 安装失败，请手动安装")
                return False

    print("  [OK] 依赖安装完成")
    return True


def check_cuda():
    """检查 CUDA 可用性"""
    print_step("Step 3/5: 检查 GPU / CUDA")
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  [OK] CUDA 可用")
            print(f"  GPU: {gpu_name}")
            print(f"  CUDA 版本: {torch.version.cuda}")
            print(f"  PyTorch 版本: {torch.__version__}")
        else:
            print(f"  [WARN] CUDA 不可用，将使用 CPU 训练")
            print(f"  [INFO] 如需 GPU 加速，请安装 CUDA 版 PyTorch：")
            print(f"         pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124")
    except ImportError:
        print("  [WARN] PyTorch 未安装，跳过 CUDA 检查")
    return True


def setup_streamlit_config():
    """配置 Streamlit（关闭遥测和邮箱提示）"""
    print_step("Step 4/5: 配置 Streamlit")

    config_dir = os.path.join(os.path.expanduser("~"), ".streamlit")
    os.makedirs(config_dir, exist_ok=True)

    credentials_path = os.path.join(config_dir, "credentials.toml")
    if not os.path.exists(credentials_path):
        with open(credentials_path, "w", encoding="utf-8") as f:
            f.write('[general]\nemail = ""\n')
        print("  [OK] 已禁用邮箱提示")

    config_path = os.path.join(config_dir, "config.toml")
    # 仅在文件不存在时写入，保留用户已有配置
    if not os.path.exists(config_path):
        with open(config_path, "w", encoding="utf-8") as f:
            f.write("""[server]
headless = true
enableXsrfProtection = false
enableCORS = false

[browser]
gatherUsageStats = false
serverAddress = "localhost"
""")
        print("  [OK] Streamlit 配置已创建")
    else:
        print("  [OK] Streamlit 配置已存在，保留现有设置")

    return True


def launch_streamlit():
    """启动 Streamlit"""
    print_step("Step 5/5: 启动工业设备智能运维平台")

    app_path = os.path.join(PROJECT_ROOT, "app.py")
    if not os.path.exists(app_path):
        print(f"  [ERR] app.py 未找到: {app_path}")
        return False

    # 尝试多个端口
    ports = [8501, 8502, 8503, 8504, 8505]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"

    for port in ports:
        # 检查端口是否可用
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        port_free = sock.connect_ex(('localhost', port)) != 0
        sock.close()

        if not port_free:
            print(f"  端口 {port} 已被占用，尝试下一个...")
            continue

        print(f"  启动中...")
        print(f"  浏览器将自动打开 http://localhost:{port}")
        print(f"  按 Ctrl+C 可停止平台")
        print(f"")

        try:
            subprocess.run(
                [sys.executable, '-m', 'streamlit', 'run', app_path,
                 f'--server.port={port}'],
                env=env,
                cwd=PROJECT_ROOT,
            )
        except KeyboardInterrupt:
            print("\n  平台已停止")
        except Exception as e:
            print(f"  [ERR] 启动失败: {e}")
            if port != ports[-1]:
                continue
            return False
        return True

    print(f"  [ERR] 所有端口 ({ports}) 都被占用")
    return False


def main():
    print("""
  ============================================================
    工业设备智能运维平台
    Intelligent Maintenance Platform for Industrial Equipment
  ============================================================
    基于深度学习的设备故障诊断与剩余寿命预测系统
    CWRU 轴承故障诊断 + NASA C-MAPSS 发动机寿命预测
  ============================================================
  """)

    # 执行启动流程
    steps = [
        check_python,
        install_dependencies,
        check_cuda,
        setup_streamlit_config,
    ]

    for step in steps:
        if not step():
            print(f"\n[ERR] 启动失败，请解决上述问题后重试。")
            input("按 Enter 退出...")
            sys.exit(1)

    if not launch_streamlit():
        input("按 Enter 退出...")
        sys.exit(1)


if __name__ == "__main__":
    main()
