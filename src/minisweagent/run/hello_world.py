"""This is the simplest possible example of how to use mini-SWE-agent with python bindings.
For a more complete example, see mini.py
"""

import logging
import os
from pathlib import Path

import typer #将 Python 函数包装成可以在终端使用的命令。
import yaml  #读取yaml配置文件

from minisweagent import package_dir
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel

app = typer.Typer()   #创建一个命令行应用对象，它负责解析终端参数，调用对应的 Python 函数。


@app.command() #装饰器，登记 main函数
def main(
    task: str = typer.Option(..., "-t", "--task", help="Task/problem statement", show_default=False, prompt=True),
    model_name: str = typer.Option(
        os.getenv("MSWEA_MODEL_NAME"),
        "-m",
        "--model",
        help="Model name (defaults to MSWEA_MODEL_NAME env var)",
        prompt="What model do you want to use?",
    ),
) -> DefaultAgent:
    logging.basicConfig(level=logging.DEBUG)
    agent = DefaultAgent(
        LitellmModel(model_name=model_name),
        LocalEnvironment(),
        **yaml.safe_load(Path(package_dir / "config" / "default.yaml").read_text())["agent"],
    )  #使agent拥有环境，模型和配置
    agent.run(task)  #run（）的结果只是返回结束信息，而Agent 对象还保存着完整的运行状态
    return agent


if __name__ == "__main__":
    app()

#装饰器先登记main()函数，然后app()，开始执行，解析命令行参数，看到-t查看目录，然后获取task参数，开始调用main