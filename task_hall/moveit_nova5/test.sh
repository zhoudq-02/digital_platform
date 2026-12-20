#!/bin/bash
set -eu
cd "$(dirname "$0")"
sim="$(cd ../../isaac-sim-6.2.0 && pwd)"
libs=("$sim"/extscache/omni.usd.libs-*)
pip=("$sim"/extscache/omni.kit.pip_archive-*/pip_prebundle)
export PYTHONPATH="${libs[0]}:${pip[0]}:$sim/exts/omni.pip.compute/pip_prebundle"
export LD_LIBRARY_PATH="${libs[0]}/bin:$sim/kit/python/lib"
exec "$sim/kit/python/bin/python3" -B test_planner.py -v
