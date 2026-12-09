import os
import platform
import signal #提供终止进程时使用的符号
import subprocess
from typing import Any

from pydantic import BaseModel

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge


class LocalEnvironmentConfig(BaseModel):
    cwd: str = ""
    env: dict[str, str] = {}  #环境变量
    timeout: int = 60  #设定单次执行命令的超时时间，这里设置为60s


class LocalEnvironment:
    def __init__(self, *, config_class: type = LocalEnvironmentConfig, **kwargs):
        """This class executes bash commands directly on the local machine."""
        self.config = config_class(**kwargs)  #收集配置参数，创建配置对象，并且保存在self.config中
    #只是管理执行流程
    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        """Execute a command in the local environment and return the result as a dict."""
        command = action.get("command", "")   #接收动作
        cwd = cwd or self.config.cwd or os.getcwd()  #获取本次工作目录
        try:
            result = _run(command, cwd, os.environ | self.config.env, timeout or self.config.timeout)
            output = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""} #将返回结果整理为字典
        except Exception as e:
            raw_output = getattr(e, "output", None)
            raw_output = (
                raw_output.decode("utf-8", errors="replace") if isinstance(raw_output, bytes) else (raw_output or "")
            )
            output = {
                "output": raw_output,
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)}, #异常类型和异常内容
            }
        self._check_finished(output)#检查是否结束
        return output

    def _check_finished(self, output: dict):
        """Raises Submitted if the output indicates task completion."""
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:]) #将第一行后的所有行拼接为一个字符串，第一行为约定的完成标记，则submission的内容为完成标记后的命令输出
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )
#收集环境信息给提示词模板用，将环境配置转化为字典，获取系统信息并且转化为字典，当前进程的变量，额外传入的变量
    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), os.environ, kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

#定义在类外，真正负责启动命令进程
def _run(command: str, cwd: str, env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    """与 subprocess.run 类似，但在超时后会终止整个进程组，从而避免子进程成为孤儿进程。"""
    process = subprocess.Popen(
        command,
        shell=True,
        text=True, #使用文字形式处理输入输出
        cwd=cwd,
        env=env,
        encoding="utf-8", 
        errors="replace", #无法解码的部分用替代字符表示
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=os.name == "posix",
        #os.name == "posix" 在 Linux、macOS 等系统上通常为 True，Windows 上为 False。在 POSIX 系统中，这样启动便于后面超时时终止整组进程。
    )
    try:
        stdout, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
        stdout, _ = process.communicate()
        raise subprocess.TimeoutExpired(command, timeout, output=stdout)
    return subprocess.CompletedProcess(command, process.returncode, stdout=stdout)
