"""
PROJECT ATLAS — Level 2 Optimized Autonomous Mission Controller (Python)
Zero-dependency controller using AtlasClient.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sdk" / "python"))

from atlas_client import AtlasClient  # noqa: E402

JOINT_LIMITS: List[Tuple[float, float]] = [
    (-2.967, 2.967),   # J1
    (-1.745, 2.094),   # J2
    (-2.269, 2.094),   # J3
    (-3.142, 3.142),   # J4
    (-2.094, 2.094),   # J5
    (-3.142, 3.142),   # J6
]
JOINT_MAX_SPEEDS: List[float] = [2.2, 2.0, 2.4, 3.2, 3.2, 4.0]


def joint_dist(q1: List[float], q2: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(q1, q2)))


def est_move_cost(q1: List[float], q2: List[float]) -> float:
    # Combine slowest-joint travel time (primary) with L1 joint movement
    t_est = max(abs(a - b) / v for a, b, v in zip(q1, q2, JOINT_MAX_SPEEDS))
    l1 = sum(abs(a - b) for a, b in zip(q1, q2))
    return t_est + 0.08 * l1


def joint_lerp(q1: List[float], q2: List[float], t: float) -> List[float]:
    return [a + t * (b - a) for a, b in zip(q1, q2)]


def is_segment_clear(
    client: AtlasClient,
    q_from: List[float],
    q_to: List[float],
    margin: float = 0.004,
) -> bool:
    res = client.check_collision(
        {"fromJoints": q_from, "toJoints": q_to},
        {"safetyMargin": margin},
    )
    return bool(res.get("ok") and not res["data"].get("colliding", True))


def is_config_clear(
    client: AtlasClient,
    q: List[float],
    margin: float = 0.004,
) -> bool:
    res = client.check_collision(q, {"safetyMargin": margin})
    return bool(res.get("ok") and not res["data"].get("colliding", True))


def extract_ik_solutions(data: Dict[str, Any]) -> List[List[float]]:
    candidates: List[List[float]] = []
    if data.get("joints"):
        candidates.append(data["joints"])
    for sol in data.get("allSolutions", []):
        q = sol["joints"] if isinstance(sol, dict) else sol
        if isinstance(q, list) and len(q) == 6 and q not in candidates:
            candidates.append(q)
    return candidates


def solve_best_ik(
    client: AtlasClient,
    position: List[float],
    yaw: float,
    seed_joints: List[float],
    margin: float = 0.004,
) -> Optional[List[float]]:
    res = client.solve_ik(
        {"position": position, "yaw": yaw},
        {"seedJoints": seed_joints},
    )
    if not res.get("ok"):
        return None
    valid = [
        q for q in extract_ik_solutions(res["data"])
        if is_config_clear(client, q, margin=margin)
    ]
    if not valid:
        return None
    return min(valid, key=lambda q: est_move_cost(seed_joints, q))


def get_tcp_position(client: AtlasClient, joints: List[float]) -> List[float]:
    fk = client.compute_fk(joints)
    if fk.get("ok"):
        data = fk["data"]
        for key in ("endEffectorPose", "tcp", "ee", "endEffector"):
            val = data.get(key)
            if isinstance(val, dict) and isinstance(val.get("position"), list):
                return val["position"]
            if isinstance(val, list) and len(val) == 3:
                return val
        if isinstance(data.get("position"), list):
            return data["position"]
    return [0.38, 0.0, 0.50]


def generate_detour_waypoints(p_start: List[float], p_goal: List[float]) -> List[List[float]]:
    mx = 0.5 * (p_start[0] + p_goal[0])
    my = 0.5 * (p_start[1] + p_goal[1])
    ang_s = math.atan2(p_start[1], p_start[0])
    ang_g = math.atan2(p_goal[1], p_goal[0])
    ang_mid = 0.5 * (ang_s + ang_g)

    candidates: List[List[float]] = []

    # 1. Corridor / over-barrier arcs (includes low-to-mid heights for efficiency_corridor)
    for z in (0.34, 0.42, 0.50, 0.58, 0.68, 0.78):
        candidates.append([mx, my, z])

    # 2. Outer radial arcs around tall pillars or inner racks
    for r in (0.54, 0.62, 0.70):
        for z in (0.28, 0.42, 0.56):
            candidates.append([r * math.cos(ang_mid), r * math.sin(ang_mid), z])

    # 3. Forward / lateral detours
    for x in (0.56, 0.66):
        for y in (0.0, 0.25, -0.25, 0.42, -0.42):
            for z in (0.30, 0.48):
                candidates.append([x, y, z])

    # 4. Inner pull-back detours
    for z in (0.40, 0.58, 0.74):
        candidates.append([0.24, my, z])
        candidates.append([0.24, 0.0, z])

    return candidates


def shortcut_path(
    client: AtlasClient,
    path: List[List[float]],
    margin: float = 0.004,
) -> List[List[float]]:
    if len(path) <= 2:
        return path
    pruned = [path[0]]
    idx = 0
    while idx < len(path) - 1:
        next_idx = idx + 1
        for candidate in range(len(path) - 1, idx, -1):
            if is_segment_clear(client, path[idx], path[candidate], margin=margin):
                next_idx = candidate
                break
        pruned.append(path[next_idx])
        idx = next_idx
    return pruned


def rrt_connect_plan(
    client: AtlasClient,
    q_start: List[float],
    q_goal: List[float],
    margin: float = 0.004,
    max_iters: int = 350,
    step_size: float = 0.55,
) -> Optional[List[List[float]]]:
    rng = random.Random(42)
    tree_a: List[List[float]] = [q_start]
    parent_a: List[int] = [-1]
    tree_b: List[List[float]] = [q_goal]
    parent_b: List[int] = [-1]

    def nearest(tree: List[List[float]], target: List[float]) -> int:
        return min(range(len(tree)), key=lambda i: joint_dist(tree[i], target))

    def steer(q_from: List[float], q_to: List[float]) -> List[float]:
        d = joint_dist(q_from, q_to)
        if d <= step_size:
            return q_to
        return joint_lerp(q_from, q_to, step_size / d)

    def trace(tree: List[List[float]], parents: List[int], idx: int) -> List[List[float]]:
        out: List[List[float]] = []
        while idx != -1:
            out.append(tree[idx])
            idx = parents[idx]
        out.reverse()
        return out

    swapped = False
    for it in range(max_iters):
        if it % 5 == 0:
            q_rand = tree_b[rng.randrange(len(tree_b))]
        else:
            q_rand = [rng.uniform(lo, hi) for lo, hi in JOINT_LIMITS]

        idx_a = nearest(tree_a, q_rand)
        q_new = steer(tree_a[idx_a], q_rand)
        if not is_segment_clear(client, tree_a[idx_a], q_new, margin=margin):
            tree_a, tree_b = tree_b, tree_a
            parent_a, parent_b = parent_b, parent_a
            swapped = not swapped
            continue

        tree_a.append(q_new)
        parent_a.append(idx_a)
        new_idx_a = len(tree_a) - 1

        idx_b = nearest(tree_b, q_new)
        while True:
            q_step = steer(tree_b[idx_b], q_new)
            if not is_segment_clear(client, tree_b[idx_b], q_step, margin=margin):
                break
            tree_b.append(q_step)
            parent_b.append(idx_b)
            idx_b = len(tree_b) - 1
            if joint_dist(q_step, q_new) < 1e-4:
                path_a = trace(tree_a, parent_a, new_idx_a)
                path_b = trace(tree_b, parent_b, idx_b)
                path_b.reverse()
                full = path_a + path_b[1:]
                if swapped:
                    full.reverse()
                return shortcut_path(client, full, margin=margin)

        tree_a, tree_b = tree_b, tree_a
        parent_a, parent_b = parent_b, parent_a
        swapped = not swapped

    return None


def plan_joint_path(
    client: AtlasClient,
    q_start: List[float],
    q_goal: List[float],
    yaw_hint: float = 0.0,
    margin: float = 0.004,
) -> Optional[List[List[float]]]:
    if is_segment_clear(client, q_start, q_goal, margin=margin):
        return [q_start, q_goal]

    p_start = get_tcp_position(client, q_start)
    p_goal = get_tcp_position(client, q_goal)
    best_path: Optional[List[List[float]]] = None
    best_cost = float("inf")

    for wp in generate_detour_waypoints(p_start, p_goal):
        ik = client.solve_ik({"position": wp, "yaw": yaw_hint}, {"seedJoints": q_start})
        if not ik.get("ok"):
            continue
        for q_mid in extract_ik_solutions(ik["data"]):
            cost = est_move_cost(q_start, q_mid) + est_move_cost(q_mid, q_goal)
            if cost >= best_cost:
                continue
            if is_segment_clear(client, q_start, q_mid, margin=margin) and is_segment_clear(
                client, q_mid, q_goal, margin=margin
            ):
                best_cost = cost
                best_path = [q_start, q_mid, q_goal]

    if best_path is not None:
        return best_path

    rrt_path = rrt_connect_plan(client, q_start, q_goal, margin=margin)
    if rrt_path is not None:
        return rrt_path

    if margin > 0.001:
        return rrt_connect_plan(client, q_start, q_goal, margin=0.001)

    return None


def execute_joint_path(
    client: AtlasClient,
    path: List[List[float]],
    speed_scale: float = 1.0,
) -> List[float]:
    if len(path) >= 2:
        tcp_pts = [get_tcp_position(client, q) for q in path]
        client.set_planned_path(tcp_pts)
    for q in path[1:]:
        res = client.move_joints(q, {"speedScale": speed_scale})
        if not res.get("ok"):
            raise RuntimeError(f"moveJoints failed: {res.get('code')} - {res.get('message')}")
    return client.get_joint_positions()["data"]


def move_to_target_safe(
    client: AtlasClient,
    position: List[float],
    yaw: float,
    speed_scale: float = 1.0,
    margin: float = 0.004,
) -> List[float]:
    q_curr = client.get_joint_positions()["data"]
    q_goal = solve_best_ik(client, position, yaw, q_curr, margin=margin)
    if q_goal is None:
        q_goal = solve_best_ik(client, position, yaw, q_curr, margin=0.001)
    if q_goal is None:
        raise RuntimeError(f"No collision-free IK found for position={position}, yaw={yaw}")
    path = plan_joint_path(client, q_curr, q_goal, yaw_hint=yaw, margin=margin)
    if path is None:
        raise RuntimeError(f"Failed to plan collision-free path to {position}")
    return execute_joint_path(client, path, speed_scale=speed_scale)


def read_object_pose_avg(client: AtlasClient, object_id: str, samples: int = 3) -> Dict[str, Any]:
    poses = [client.get_object_pose(object_id)["data"] for _ in range(samples)]
    avg_pos = [
        sum(p["position"][i] for p in poses) / len(poses)
        for i in range(3)
    ]
    out = dict(poses[-1])
    out["position"] = avg_pos
    return out


def compute_place_pose(env: Dict[str, Any], obj_pose: Dict[str, Any]) -> Tuple[List[float], float]:
    dest = env["destination"]
    dest_pos = dest.get("position") or dest.get("center")
    dx, dy = float(dest_pos[0]), float(dest_pos[1])
    obj_h = float(obj_pose.get("size", [0.07, 0.07, 0.08])[2])

    surface_z: Optional[float] = None
    if "surfaceZ" in dest:
        surface_z = float(dest["surfaceZ"])
    else:
        for plat in env.get("platforms", []):
            p_pos = plat.get("position") or plat.get("center")
            p_size = plat.get("size")
            if p_pos and math.hypot(p_pos[0] - dx, p_pos[1] - dy) < 0.12:
                if "topZ" in plat:
                    surface_z = float(plat["topZ"])
                elif p_size:
                    surface_z = float(p_pos[2]) + 0.5 * float(p_size[2])
                break

    if surface_z is not None:
        place_z = surface_z + 0.5 * obj_h + 0.004
    else:
        dz = float(dest_pos[2])
        if abs(dz - obj_pose["position"][2]) < 0.02:
            place_z = dz + 0.004
        else:
            place_z = dz + 0.5 * obj_h + 0.004

    place_yaw = float(dest.get("yaw", 0.0))
    return [dx, dy, place_z], place_yaw


def grasp_with_recovery(
    client: AtlasClient,
    object_id: str,
    max_attempts: int = 4,
) -> None:
    for attempt in range(1, max_attempts + 1):
        res = client.close_gripper()
        grip = client.inspect_gripper()["data"]
        if res.get("ok") and grip.get("holdingObjectId") == object_id:
            return

        print(
            f"[controller] Grasp attempt {attempt} failed "
            f"(code={res.get('code')}, holding={grip.get('holdingObjectId')}); recovering..."
        )
        client.open_gripper()

        # On first GRIPPER_SLIP_FAULT, retry in place (matches REC-06, saves 1 move + 0.15s)
        if attempt >= 2 or res.get("code") != "GRIPPER_SLIP_FAULT":
            fresh = read_object_pose_avg(client, object_id, samples=3)
            pos = fresh["position"]
            yaw = float(fresh.get("yaw", 0.0))
            move_to_target_safe(client, pos, yaw, speed_scale=1.0, margin=0.002)

    raise RuntimeError(f"Failed to grasp {object_id} after {max_attempts} attempts.")


def run_mission(client: AtlasClient) -> None:
    env = client.scan_environment()["data"]
    print(f"[controller] Scenario: {env['scenarioId']}")

    objects = env.get("objects", [])
    target_obj = next((o for o in objects if o.get("id") == "EM-01"), objects[0])
    obj_id = target_obj["id"]

    obj_pose = read_object_pose_avg(client, obj_id, samples=3)
    ox, oy, oz = obj_pose["position"]
    obj_yaw = float(obj_pose.get("yaw", 0.0))
    place_pos, place_yaw = compute_place_pose(env, obj_pose)
    px, py, pz = place_pos

    # 1. Move to grasp (direct if collision-free, else via pre-pick hover)
    q_curr = client.get_joint_positions()["data"]
    q_pick = solve_best_ik(client, [ox, oy, oz], obj_yaw, q_curr, margin=0.002)
    if q_pick is not None and is_segment_clear(client, q_curr, q_pick, margin=0.002):
        execute_joint_path(client, [q_curr, q_pick], speed_scale=1.0)
    else:
        move_to_target_safe(client, [ox, oy, oz + 0.12], obj_yaw, speed_scale=1.0)
        move_to_target_safe(client, [ox, oy, oz], obj_yaw, speed_scale=1.0, margin=0.002)

    # 2. Grasp with slip recovery
    grasp_with_recovery(client, obj_id)

    # 3. Transit to place (direct / single-detour if clear, else fallback via hover waypoints)
    q_after_pick = client.get_joint_positions()["data"]
    q_place = solve_best_ik(client, [px, py, pz], place_yaw, q_after_pick, margin=0.002)
    direct_path = (
        plan_joint_path(client, q_after_pick, q_place, yaw_hint=place_yaw, margin=0.002)
        if q_place is not None
        else None
    )
    if direct_path is not None:
        execute_joint_path(client, direct_path, speed_scale=1.0)
    else:
        move_to_target_safe(client, [ox, oy, oz + 0.12], obj_yaw, speed_scale=1.0)
        move_to_target_safe(client, [px, py, pz + 0.12], place_yaw, speed_scale=1.0)
        move_to_target_safe(client, [px, py, pz], place_yaw, speed_scale=1.0, margin=0.002)

    # 4. Release object cleanly (no post-release retract needed)
    rel = client.open_gripper()
    if not rel.get("ok"):
        raise RuntimeError(f"openGripper failed: {rel.get('code')} - {rel.get('message')}")

    status = client.get_mission_status()["data"]
    print(f"[controller] Mission success={status.get('success')} | reason={status.get('reason')}")


if __name__ == "__main__":
    import traceback
    with AtlasClient() as atlas:
        try:
            run_mission(atlas)
        except Exception:
            print(traceback.format_exc(), flush=True)
            sys.exit(1)