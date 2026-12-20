"""为当前工程注册 Ubuntu 应用菜单入口，移动工程目录后可重新运行。"""
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def desktop_exec(path):
    # Desktop Entry parses string escapes before Exec parses its quoted argument.
    value = str(path).replace("%", "%%")
    for token in ('\\', '"', '`', '$'):
        value = value.replace(token, '\\' + token)
    return '"' + value.replace('\\', '\\\\') + '"'


def main():
    project = Path(__file__).resolve().parent
    data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    applications = data_home / "applications"
    applications.mkdir(parents=True, exist_ok=True)
    title = (project / "task_hall/platform_title.txt").read_text(encoding="utf-8").strip()
    entries = (
        ("digital-task-hall", title, "platform", "applications-science", "模拟清洁公共卫生间"),
        ("digital-task-hall-editor", "公厕场景编辑器", "editor", "applications-engineering", "在 Isaac Sim 中编辑公厕场景"),
    )
    for key, name, mode, icon, comment in entries:
        target = applications / (key + ".desktop")
        content = (
            f"[Desktop Entry]\nType=Application\nName={name}\nComment={comment}\n"
            f"Exec={desktop_exec(project / 'start.sh')} {mode}\nIcon={icon}\n"
            "Terminal=false\nCategories=Science;Robotics;\nKeywords=数字孪生;清洁;机器人;平台;Isaac;Robot;\n"
        )
        with NamedTemporaryFile("w", dir=applications, delete=False, encoding="utf-8") as stream:
            stream.write(content)
        tmp = Path(stream.name)
        tmp.chmod(0o644)
        tmp.replace(target)


if __name__ == "__main__":
    main()
