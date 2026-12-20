"""在 VS Code 中运行此文件，打开数字孪生平台。"""

import os
from pathlib import Path


def launch(mode="platform"):
    launcher = Path(__file__).resolve().with_name("start.sh")
    os.execv(launcher, [str(launcher), mode])


if __name__ == "__main__":
    launch()
