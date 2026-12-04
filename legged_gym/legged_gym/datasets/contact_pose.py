"""Hindsight labels for fixed anatomical contact frames, not collision points.

All quaternions use xyzw. Rotation-6D concatenates the first and second columns
of the rotation matrix. Targets are expressed in the observation-time base-yaw
frame, including subtraction of base height.
"""

import math

import torch


BODY_NAMES = ("left_foot", "right_foot", "pelvis")


def quat_conjugate(q):
    return torch.cat((-q[..., :3], q[..., 3:]), dim=-1)


def quat_mul(a, b):
    av, bv = a[..., :3], b[..., :3]
    return torch.cat((a[..., 3:] * bv + b[..., 3:] * av
                      + torch.cross(av, bv, dim=-1),
                      a[..., 3:] * b[..., 3:] - (av * bv).sum(-1, keepdim=True)), -1)


def quat_apply(q, v):
    qv = q[..., :3].expand_as(v)
    uv = 2 * torch.cross(qv, v, dim=-1)
    return v + q[..., 3:] * uv + torch.cross(qv, uv, dim=-1)


def yaw_quat(q):
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack((zero, zero, torch.sin(yaw / 2), torch.cos(yaw / 2)), -1)


def rotation_6d(q):
    x_axis = torch.zeros_like(q[..., :3])
    y_axis = torch.zeros_like(x_axis)
    x_axis[..., 0] = 1
    y_axis[..., 1] = 1
    return torch.cat((quat_apply(q, x_axis), quat_apply(q, y_axis)), -1)


def contact_runs(mask):
    """Return half-open intervals for a one-dimensional bool tensor."""
    padded = torch.cat((torch.tensor([False]), mask.cpu().bool(), torch.tensor([False])))
    edges = padded[1:].to(torch.int8) - padded[:-1].to(torch.int8)
    return list(zip((edges == 1).nonzero().flatten().tolist(),
                    (edges == -1).nonzero().flatten().tolist()))


def label_contact_poses(root_state, frame_pos, frame_quat, contact,
                        dt, horizon_s=1.5, min_contact_steps=10,
                        pose_average_steps=5):
    """Label one complete episode on CPU; never search across episode boundaries.

    State: 0=no target, 1=upcoming, 2=maintained. Invalid poses are zero and MUST
    be masked. A false ``supervision_mask`` is an unobserved future, not a
    negative occupancy label. Labels at the trajectory's start may describe a
    contact already active when recording began (onset is then left-censored).
    """
    if dt <= 0 or horizon_s <= 0 or min_contact_steps < 1 or pose_average_steps < 1:
        raise ValueError("dt, horizon and contact/averaging lengths must be positive")
    length, bodies = contact.shape
    if length == 0 or root_state.shape != (length, 13):
        raise ValueError("Expected nonempty root_state [T,13] and contact [T,B]")
    if frame_pos.shape != (length, bodies, 3) or frame_quat.shape != (length, bodies, 4):
        raise ValueError("Contact frame positions/quaternions must be [T,B,3/4]")
    root_state, frame_pos, frame_quat, contact = [
        value.detach().cpu() for value in (root_state, frame_pos, frame_quat, contact)]
    if not all(torch.isfinite(value).all() for value in (root_state, frame_pos, frame_quat)):
        raise ValueError("Non-finite physical states cannot be labeled")
    if torch.any(frame_quat.norm(dim=-1) < 1e-6) or torch.any(root_state[:, 3:7].norm(dim=-1) < 1e-6):
        raise ValueError("Invalid zero quaternion")
    frame_quat = torch.nn.functional.normalize(frame_quat, dim=-1)
    filtered = torch.zeros_like(contact, dtype=torch.bool)
    valid = torch.zeros_like(filtered)
    state = torch.zeros_like(contact, dtype=torch.int8)
    source = torch.full_like(contact, -1, dtype=torch.long)
    time_to_contact = torch.zeros_like(contact, dtype=torch.float)
    position_world = torch.zeros_like(frame_pos)
    quaternion_world = torch.zeros_like(frame_quat)
    horizon_steps = int(math.floor(horizon_s / dt + 1e-6))
    times = torch.arange(length)
    for body in range(bodies):
        for start, end in contact_runs(contact[:, body]):
            if end - start < min_contact_steps:
                continue
            filtered[start:end, body] = True
            # A short average near onset suppresses collision jitter without
            # leaking a later, potentially different posture into the target.
            stop = min(end, start + pose_average_steps)
            q = frame_quat[start:stop, body]
            q = torch.where((q * q[:1]).sum(-1, keepdim=True) < 0, -q, q)
            q = torch.nn.functional.normalize(q.mean(0), dim=-1)
            p = frame_pos[start:stop, body].mean(0)
            upcoming = (times >= max(0, start - horizon_steps)) & (times < start)
            # Preserve the earlier contact while it is being maintained.
            selected = (upcoming | ((times >= start) & (times < end))) & ~valid[:, body]
            valid[selected, body] = True
            state[selected, body] = torch.where(times[selected] < start, 1, 2).to(torch.int8)
            source[selected, body] = start
            time_to_contact[selected, body] = (start - times[selected]).clamp(min=0) * dt
            position_world[selected, body] = p
            quaternion_world[selected, body] = q

    root_q = torch.nn.functional.normalize(root_state[:, 3:7], dim=-1)
    inverse_heading = quat_conjugate(yaw_quat(root_q))[:, None, :].expand(-1, bodies, -1)
    position = quat_apply(inverse_heading, position_world - root_state[:, None, :3])
    quaternion = quat_mul(inverse_heading, quaternion_world)
    orientation = rotation_6d(quaternion)
    for value in (position, quaternion, orientation):
        value[~valid] = 0
    complete_future = times + horizon_steps < length
    return {
        "contact_filtered": filtered,
        "target_valid": valid,
        "target_state": state,
        "target_source_step": source,
        "target_time_s": time_to_contact,
        "target_position_world": position_world,
        "target_quaternion_world": quaternion_world,
        "target_position_base_yaw": position,
        "target_quaternion_base_yaw": quaternion,
        "target_rotation_6d_base_yaw": orientation,
        "supervision_mask": valid | complete_future[:, None],
    }


def sitdown_contact_evidence(frame_pos, foot_force, seat_robot_force,
                             chair_force, chair_state, chair_size,
                             force_threshold=5.0, seat_xy_margin=0.05,
                             seat_height_tolerance=0.10,
                             foot_height_tolerance=0.08):
    """Conservative net-force + geometry proxy; does not identify contact pairs.

    Last dimensions are B=3 anatomical frames and B=2 summed foot forces.
    Seat robot force is summed over pelvis/upper-thigh collision bodies.
    The non-colliding pelvis marker must never be used as a force sensor.
    Require a downward chair reaction too, so geometry alone cannot turn a
    hovering pose or an unrelated robot self-collision into a seat contact.
    """
    seat_local = quat_apply(quat_conjugate(chair_state[..., 3:7]),
                            frame_pos[..., 2, :] - chair_state[..., :3])
    inside = (seat_local[..., :2].abs() <= chair_size[..., :2] / 2 + seat_xy_margin).all(-1)
    height_error = (seat_local[..., 2] - chair_size[..., 2] / 2).abs()
    feet = ((foot_force[..., 2] > force_threshold)
            & (frame_pos[..., :2, 2].abs() < foot_height_tolerance))
    seat = (inside & (height_error < seat_height_tolerance)
            & (seat_robot_force[..., 2] > force_threshold)
            & (chair_force[..., 2] < -force_threshold))
    return torch.cat((feet, seat[..., None]), -1)


def stable_seating_mask(root_state, pelvis_state, contact, linear_speed=0.2,
                         angular_speed=0.5):
    up = torch.zeros_like(root_state[..., :3])
    up[..., 2] = 1
    upright = quat_apply(root_state[..., 3:7], up)[..., 2] > 0.7
    return (contact[..., 2] & upright
            & (pelvis_state[..., 7:10].norm(dim=-1) < linear_speed)
            & (pelvis_state[..., 10:13].norm(dim=-1) < angular_speed))


def oracle_elevation(root_state, chair_state, chair_size, grid_xy):
    """Analytic floor + yaw-only seat-box height scan; NO sensor occlusion.

    Output [N,P,3] is in the base-yaw frame. Only valid for the current SitDown
    plane/box environment, whose seats are constrained to yaw rotations.
    """
    n = root_state.shape[0]
    points = torch.zeros(n, grid_xy.shape[0], 3, device=root_state.device)
    points[..., :2] = grid_xy
    heading = yaw_quat(root_state[:, 3:7])[:, None, :]
    world = quat_apply(heading, points) + root_state[:, None, :3]
    local = quat_apply(quat_conjugate(chair_state[:, None, 3:7]),
                       world - chair_state[:, None, :3])
    inside = (local[..., :2].abs() <= chair_size[:, None, :2] / 2).all(-1)
    top = chair_state[:, 2:3] + chair_size[:, 2:3] / 2
    points[..., 2] = torch.where(inside, top, torch.zeros_like(top)) - root_state[:, 2:3]
    return points
