# proxychains4  python ./run_evolution.py main.py
import subprocess
import time
import datetime
import os
import sys

logs_dir = "logs"


def run_python_script(script_path, subdir="", restart_count=0):
    """运行Python脚本并记录输出到 `logs/<subdir>/`，脚本退出后等待重启。"""

    while True:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            # 构造并确保日志目录存在
            log_dir = os.path.join(logs_dir, subdir) if subdir else logs_dir
            os.makedirs(log_dir, exist_ok=True)

            filename = os.path.join(
                log_dir, f"{timestamp}_重启{restart_count+1:04d}.txt"
            )

            print(f"第{restart_count+1}次启动 - 输出保存到: {filename}")

            # 打开文件用于记录输出
            with open(filename, "w", encoding="utf-8") as f:
                # 写入启动信息
                start_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"程序启动时间: {start_time}\n")
                f.write(f"重启次数: {restart_count + 1}\n")
                f.write("=" * 50 + "\n")

                # 使用当前 Python 可执行文件运行目标脚本
                process = subprocess.Popen(
                    [sys.executable, script_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    bufsize=1,
                )

                # 实时读取输出并保存
                for line in process.stdout:
                    if line is None:
                        break
                    timestamp_line = datetime.datetime.now().strftime("%H:%M:%S")
                    line_with_time = f"[{timestamp_line}] {line}"
                    print(line_with_time.rstrip())
                    f.write(line_with_time)
                    f.flush()

                # 等待进程结束并记录退出信息
                return_code = process.wait()

                end_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write("\n" + "=" * 50 + "\n")
                f.write(f"程序退出时间: {end_time}\n")
                f.write(f"退出代码: {return_code}\n")

            print(f"程序退出，返回代码: {return_code}")

        except FileNotFoundError:
            print(f"错误: 找不到文件 {script_path}")
            sys.exit(1)
        except Exception as e:
            error_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            print(f"运行过程中发生错误: {e}")
            # 尝试将错误信息写入日志目录或当前目录
            try:
                err_file = os.path.join(
                    log_dir if "log_dir" in locals() else ".", f"error_{error_time}.txt"
                )
                with open(err_file, "w", encoding="utf-8") as ef:
                    ef.write(
                        f"错误时间: {datetime.datetime.now()}\n错误信息: {str(e)}\n"
                    )
            except Exception:
                pass

        # 等待一段时间后重启
        print("等待5秒后重启...")
        time.sleep(5)
        restart_count += 1


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("使用方法: python run_evolution.py <要监控的python脚本> [日志子目录]")
        print("示例: python run_evolution.py my_script.py my_subdir")
        sys.exit(1)

    target_script = sys.argv[1]
    subdir = sys.argv[2] if len(sys.argv) >= 3 else ""

    # 检查文件是否存在
    if not os.path.exists(target_script):
        print(f"错误: 文件 '{target_script}' 不存在")
        sys.exit(1)

    print(f"开始监控脚本: {target_script}")
    print("按 Ctrl+C 停止监控")
    print("-" * 50)

    try:
        run_python_script(target_script, subdir)
    except KeyboardInterrupt:
        print("\n监控已停止")
