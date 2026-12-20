"""Run with bash test.sh. Reads the actual USD collision models, never a controller."""
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
from bridge import ARM, LINKS, ROOT, pose, scene, solve


def request(name):
    stage = Usd.Stage.Open(str(ROOT.parent / (name + ".usda")))
    cache = UsdGeom.XformCache()
    def mat(link):
        frame = stage.GetPrimAtPath(ARM + link)
        return np.asarray(cache.GetLocalToWorldTransform(frame)).T.copy()
    links = {link: mat(link) for link in LINKS}
    job = scene(stage, links)
    # Use the pose behind the USD link transforms when placing test obstacles.
    initial = [stage.GetPrimAtPath(f"{ARM}Joints/joint{i}").GetAttribute(
        "state:angular:physics:position").Get() for i in range(1, 7)]
    job.update(start=np.radians(initial).tolist(), vmax=[1.74]*6, amax=[4.71]*6)
    tcp = mat("gripper_base_link")
    tcp[:3, 3] = np.mean([mat(f"gripper_finger{i}_finger_tip_link/PadCenter")[:3, 3]
                          for i in (1, 2)], axis=0)
    return job, links, tcp


class Planning(unittest.TestCase):
    def test_vacuum_transfer_reserves_room_around_spout(self):
        stage = Usd.Stage.Open(str(ROOT.parent / "restroom.usda"))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            stage.GetPrimAtPath("/World/Robot").GetAttribute("xformOp:translate:spawn").Set((.72, 2.06, .003))
        cache = UsdGeom.XformCache()
        links = {key: np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ARM + key))).T
                 for key in LINKS}

        def sizes(attached):
            return {item["name"]: np.array(item["size"]) for item in scene(stage, links, attached)["world"]}

        bare = sizes(None)
        loaded = sizes("/World/Robot/DetachableTools/Vacuum")
        wash = "/World/Interior/Men/Wash/"
        spout = wash + "Basin02/WallMixer/Spout"
        np.testing.assert_allclose(loaded[spout] - bare[spout], [.100]*3)
        np.testing.assert_allclose(loaded[wash+"Countertop"], bare[wash+"Countertop"])

    def test_both_scenes(self):
        for name in ("three_zones", "restroom"):
            job, links, tcp = request(name)
            self.assertTrue(any(b["name"].startswith("/World/Robot/Base/") for b in job["world"]))
            if name == "restroom":
                for part in ("RestroomArmRiser", "DetachableTools", "CleaningToolRack"):
                    self.assertTrue(any(part in b["name"] for b in job["world"]))
            job["goal"] = np.radians([0, 43, -125, -12, 85, 0]).tolist()
            times, q, _ = solve(job)
            self.assertGreater(len(times), 5)
            self.assertLessEqual(np.max(abs(np.diff(q, axis=0)) / np.diff(times)[:, None]), 1.741)

    def test_tcp_and_unreachable(self):
        job, links, tcp = request("three_zones")
        job["offset"] = pose(np.linalg.solve(links["Link6"], tcp))
        tcp[0, 3] += .08
        job["tcp"] = pose(np.linalg.solve(links["base_link"], tcp))
        _, q, _ = solve(job)
        self.assertGreater(np.linalg.norm(q[-1] - q[0]), .05)
        job["tcp"]["p"][0] += 10.
        with self.assertRaisesRegex(RuntimeError, "逆解"):
            solve(job)

    def test_obstacle_and_blocked_goal(self):
        job, links, _ = request("three_zones")
        job["goal"] = job["start"].copy()
        # The front sensor housing now occupies the original positive-yaw goal.
        job["goal"][0] += 1.5
        with self.assertRaisesRegex(RuntimeError, "终点碰撞 .*Perception/Front/Housing"):
            solve(job)
        # Mirror the synthetic obstacle sweep so the unblocked goal is reachable.
        job["goal"][0] = job["start"][0] - 1.5
        self.assertFalse(solve(job)[2])
        flange = np.linalg.solve(links["base_link"], links["Link6"])[:3, 3]
        def obstacle(angle):
            return Rotation.from_rotvec([0, 0, angle]).apply(flange).tolist()
        job["world"].append(dict(name="block", size=[.04]*3, p=obstacle(-.75), q=[0, 0, 0, 1]))
        _, q, detour = solve(job)
        self.assertTrue(detour)
        self.assertGreater(np.max(abs(q[:, 1:] - q[0, 1:])), .01)
        job["world"][-1]["p"] = obstacle(-1.5)
        with self.assertRaisesRegex(RuntimeError, "终点碰撞 .*block"):
            solve(job)

    def test_payload_against_forearm(self):
        # The bare flange SRDF skips this pair. A long carried item can reach Link3.
        job, links, _ = request("three_zones")
        root = ET.fromstring(job["urdf"])
        center = root.find("link[@name='Link3']/collision/origin").get("xyz")
        tool = np.linalg.solve(links["Link6"], links["Link3"]) @ np.r_[np.fromstring(center, sep=" "), 1.]
        body = ET.SubElement(root.find("link[@name='Link6']"), "collision")
        ET.SubElement(body, "origin", xyz=" ".join(map(str, tool[:3])))
        ET.SubElement(ET.SubElement(body, "geometry"), "box", size=".02 .02 .02")
        job["urdf"] = ET.tostring(root, encoding="unicode")
        job["goal"] = job["start"]
        with self.assertRaisesRegex(RuntimeError, "起点碰撞 Link3 / Link6"):
            solve(job)

    def test_velocity_and_acceleration_control_time_independently(self):
        job, _, _ = request("restroom")
        job["start"] = np.radians([0, 22, -99, -108, 53, -5]).tolist()
        job["goal"] = np.radians([-180, 22, -99, -108, 53, -5]).tolist()

        def duration(v, a):
            t, q, detour = solve(dict(job, vmax=[np.radians(v)]*6, amax=[np.radians(a)]*6))
            self.assertFalse(detour)
            dt = np.diff(t)[:, None]
            velocity = np.degrees(np.diff(q, axis=0) / dt)
            # Segment midpoints, from rest at t=0 to rest at the goal.
            mid = np.r_[t[0], (t[1:] + t[:-1]) / 2, t[-1]]
            acceleration = np.diff(np.vstack((np.zeros(6), velocity, np.zeros(6))), axis=0)
            acceleration /= np.diff(mid)[:, None]
            self.assertLessEqual(np.max(abs(velocity)), v + 1e-6)
            self.assertLessEqual(np.max(abs(acceleration)), a + 1e-6)
            return t[-1]

        full = duration(100, 270)
        self.assertGreater(duration(50, 270), full)
        self.assertGreater(duration(100, 90), full)

    def test_vanity_fold(self):
        job, _, _ = request("restroom")
        job["start"] = np.radians([0, 43, -125, -12, 85, 0]).tolist()
        job["goal"] = np.radians([0, 22, -99, -108, 70, -5]).tolist()
        with self.assertRaisesRegex(RuntimeError, "终点碰撞 Link2 / Link6"):
            solve(job)
        for q in ([0, 28, -79, -41, 53, 0], [0, 22, -99, -108, 53, -5],
                  [-180, 22, -99, -108, 53, -5], [-180, 28, -79, -99, 53, -5],
                  [-180, 28, -79, -37, 80, -5]):
            job["goal"] = np.radians(q).tolist()
            self.assertFalse(solve(job)[2])
            job["start"] = job["goal"]

    def test_invalid_rates(self):
        job, _, _ = request("three_zones")
        job["goal"] = job["start"]
        for field in ("vmax", "amax"):
            with self.assertRaisesRegex(RuntimeError, "关节配置错误"):
                solve(dict(job, **{field: [0.]*6}))

    def test_limits(self):
        job, _, _ = request("three_zones")
        job["goal"] = [0., 0., 4., 0., 0., 0.]
        with self.assertRaisesRegex(RuntimeError, "关节范围"):
            solve(job)


if __name__ == "__main__":
    unittest.main()
