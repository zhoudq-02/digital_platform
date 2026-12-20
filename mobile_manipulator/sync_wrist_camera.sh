#!/usr/bin/env bash
# Use the platform's USD Python modules without launching Kit or a ROS driver.
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
sim="$here/../isaac-sim-6.2.0"
libs=("$sim"/extscache/omni.usd.libs-*)
pip=("$sim"/extscache/omni.kit.pip_archive-*/pip_prebundle)
export PYTHONPATH="${libs[0]}:${pip[0]}:$sim/exts/omni.pip.compute/pip_prebundle"
export LD_LIBRARY_PATH="${libs[0]}/bin:$sim/kit/python/lib"
exec "$sim/kit/python/bin/python3" -B "$here/sync_wrist_camera.py" "$@"
