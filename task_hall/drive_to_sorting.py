"""Standalone sorting-dock demonstration for the three-zone stage."""
import asyncio
import os
import runpy
from pathlib import Path

TASK_NAME = "three_zones.drive_to_sorting"


async def drive_route():
    hall = Path(os.environ.get("TASK_HALL_DIR") or Path(__file__).resolve().parent)
    drive_to = runpy.run_path(str(hall / "station_navigation.py"))["drive_to"]
    await drive_to("Sorting")


def report(task):
    try:
        task.result()
    except (InterruptedError, RuntimeError, ValueError) as exc:
        print(f"分类工位自动进站：{exc}")


loop = asyncio.get_event_loop()
if any(task.get_name() == TASK_NAME for task in asyncio.all_tasks(loop)):
    print("自动进站已在运行。")
else:
    drive_task = loop.create_task(drive_route(), name=TASK_NAME)
    drive_task.add_done_callback(report)
