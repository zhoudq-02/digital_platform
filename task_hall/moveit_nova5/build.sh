#!/bin/bash
set -eu
cd "$(dirname "$0")"
ros=/opt/ros/humble
project="$PWD/deps/opt/ros/humble"
inc=(-I/usr/include/eigen3 -I/usr/include/jsoncpp -I"$PWD/deps/usr/include" -I"$project/include/ompl-1.7")
for dir in "$project"/include "$ros"/include; do
    inc+=(-I"$dir")
    for pkg in "$dir"/*; do
        if [[ -d $pkg ]]; then inc+=(-I"$pkg"); fi
    done
done
lib=("$project/lib" "$project/lib/x86_64-linux-gnu" "$PWD/deps/usr/lib/x86_64-linux-gnu" "$ros/lib" "$ros/lib/x86_64-linux-gnu")
export LD_LIBRARY_PATH="$(IFS=:; echo "${lib[*]}")"
g++ -std=c++17 -O1 "${inc[@]}" -c planner.cpp -o planner.o
g++ planner.o "${lib[@]/#/-L}" -o planner.new \
 -lmoveit_exceptions -lmoveit_planning_scene -lmoveit_collision_detection -lmoveit_robot_model -lmoveit_robot_state \
 -lmoveit_robot_trajectory -lmoveit_trajectory_processing -lgeometric_shapes -lsrdfdom \
 -lompl -lorocos-kdl -lkdl_parser -lurdfdom_model -lyaml-cpp -ljsoncpp -lrclcpp -lrcutils -pthread
mv planner.new planner
