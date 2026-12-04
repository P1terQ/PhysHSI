"""Collect SitDown teacher episodes and hindsight contact-pose labels.

Run from legged_gym/, e.g.:
python legged_gym/scripts/collect_contact_rollouts.py --task sitdown \
    --resume_path resources/ckpt/sitdown.pt --headless --num_envs 8 --episodes 10
"""

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import isaacgym  # Must precede torch imports.
from isaacgym import gymapi
import torch

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs import *  # Register tasks.
from legged_gym.utils import class_to_dict, get_args, task_registry
from legged_gym.datasets.contact_pose import (
    BODY_NAMES, label_contact_poses, oracle_elevation, quat_apply,
    sitdown_contact_evidence, stable_seating_mask,
)
from rsl_rl.modules import ActorCritic


def collection_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--episodes", type=int, default=10,
                        help="Number of completed successful episodes to save.")
    parser.add_argument("--max_steps", type=int, default=20000,
                        help="Maximum vector-environment steps; never collect indefinitely.")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--horizon_s", type=float, default=1.5)
    parser.add_argument("--min_contact_steps", type=int, default=10)
    parser.add_argument("--pose_average_steps", type=int, default=5)
    parser.add_argument("--success_hold_s", type=float, default=0.5)
    parser.add_argument("--force_threshold", type=float, default=5.0)
    parser.add_argument("--seat_height_tolerance", type=float, default=0.10)
    parser.add_argument("--foot_offset_z", type=float, default=-0.03)
    parser.add_argument("--reset_mode", choices=("default", "random", "hybrid"), default="default",
                        help="default starts standing; random/hybrid may start mid-reference.")
    parser.add_argument("--keep_failed", action="store_true",
                        help="Save completed failures too, for diagnostics, without counting toward --episodes.")
    parser.add_argument("--no_elevation", action="store_true")
    parser.add_argument("--fixed_chair_size", action="store_true",
                        help="Disable seat-size randomization, matching play.py.")
    options, remaining = parser.parse_known_args()
    if "--help" in remaining or "-h" in remaining:
        parser.print_help()
    sys.argv = [sys.argv[0]] + remaining
    args = get_args()
    if args.task == "g1":
        args.task = "sitdown"
    if args.num_envs is None:
        args.num_envs = 8
    if args.task != "sitdown" or args.play_dataset:
        parser.error("Only physical SitDown teacher rollouts are supported")
    if not args.resume_path:
        parser.error("Pass --resume_path pointing to a teacher .pt checkpoint")
    if options.episodes < 1 or options.max_steps < 1 or args.num_envs < 1:
        parser.error("episodes, max_steps and num_envs must be positive")
    if (options.horizon_s <= 0 or options.min_contact_steps < 1
            or options.pose_average_steps < 1 or options.success_hold_s <= 0
            or options.force_threshold <= 0 or options.seat_height_tolerance <= 0):
        parser.error("Contact horizon, lengths, tolerances and thresholds must be positive")
    return args, options


class SitDownSnapshot:
    """Small optional pre-reset hook; all stored tensors own their CPU memory."""

    def __init__(self, env, options):
        self.options = options
        robot_names = env.gym.get_actor_rigid_body_names(env.envs[0], env.actor_handles[0])
        self.body_names = ["chair"] + list(robot_names)

        def index(name):
            # DOMAIN_ENV indexes the combined [chair, robot] tensor, not just
            # the robot asset. Fixed non-colliding marker links are retained.
            return env.gym.get_actor_rigid_body_index(
                env.envs[0], env.actor_handles[0], robot_names.index(name), gymapi.DOMAIN_ENV)

        self.frame_indices = [index("left_ankle_roll_link"), index("right_ankle_roll_link"),
                              index("pelvis_contact_link")]
        self.foot_indices = [[index(side + "_ankle_pitch_link"), index(side + "_ankle_roll_link")]
                             for side in ("left", "right")]
        self.seat_indices = [index(name) for name in (
            "pelvis_contour_link", "left_hip_pitch_link", "right_hip_pitch_link",
            "left_hip_roll_link", "right_hip_roll_link",
            "left_hip_yaw_link", "right_hip_yaw_link")]
        self.chair_index = env.gym.get_actor_rigid_body_index(
            env.envs[0], env.chair_handles[0], 0, gymapi.DOMAIN_ENV)
        self.offsets = torch.tensor([[0., 0., options.foot_offset_z],
                                     [0., 0., options.foot_offset_z], [0., 0., 0.]], device=env.device)
        x, y = torch.meshgrid(torch.linspace(-1.6, 1.6, 17, device=env.device),
                              torch.linspace(-1.0, 1.0, 11, device=env.device), indexing="ij")
        self.grid_xy = torch.stack((x.flatten(), y.flatten()), -1)
        self.latest = None

    def __call__(self, env):
        frame = env.rigid_body_states[:, self.frame_indices]
        position = frame[..., :3] + quat_apply(frame[..., 3:7], self.offsets[None].expand(env.num_envs, -1, -1))
        foot_force = torch.stack([env.contact_forces[:, ids].sum(1) for ids in self.foot_indices], 1)
        seat_force = env.contact_forces[:, self.seat_indices].sum(1)
        chair_force = env.contact_forces[:, self.chair_index]
        contact = sitdown_contact_evidence(
            position, foot_force, seat_force, chair_force, env.chair_states, env._chair_size,
            force_threshold=self.options.force_threshold,
            seat_height_tolerance=self.options.seat_height_tolerance)
        data = {
            "episode_step": env.episode_length_buf,
            "root_state_world": env.root_states,
            "chair_state_world": env.chair_states,
            "chair_rigid_state_world": env.rigid_body_states[:, self.chair_index],
            "frame_state_world": frame,
            "frame_position_world": position,
            "frame_quaternion_world": frame[..., 3:7],
            "joint_position": env.dof_pos,
            "joint_velocity": env.dof_vel,
            "contact_force_world": env.contact_forces,
            "foot_force_world": foot_force,
            "seat_robot_force_world": seat_force,
            "chair_force_world": chair_force,
            "contact_raw": contact,
            "stable_seating": stable_seating_mask(env.root_states, frame[:, 2], contact),
            "reward_from_previous_action": env.rew_buf,
            "done": env.reset_buf.bool(),
            "timeout": env.time_out_buf,
        }
        if not self.options.no_elevation:
            data["oracle_elevation_base_yaw"] = oracle_elevation(
                env.root_states, env.chair_states, env._chair_size, self.grid_xy)
        self.latest = {key: value.detach().to("cpu", copy=True) for key, value in data.items()}


def save_episode(frames, env_id, episode_id, env, options, output, metadata):
    raw = {key: torch.stack([frame[key] for frame in frames]) for key in frames[0]}
    labels = label_contact_poses(
        raw["root_state_world"], raw["frame_position_world"], raw["frame_quaternion_world"],
        raw["contact_raw"], env.dt, options.horizon_s, options.min_contact_steps,
        options.pose_average_steps)
    hold = max(1, int(math.ceil(options.success_hold_s / env.dt)))
    failed = bool(raw["done"][-1] and not raw["timeout"][-1])
    # Require a stable seated tail, not a brief contact followed by falling or
    # walking away. The final pre-reset physical frame is part of this check.
    success = (not failed and len(frames) >= hold
               and bool((raw["stable_seating"][-hold:]
                         & labels["contact_filtered"][-hold:, 2]).all()))
    filename = None
    if success or options.keep_failed:
        labels["supervision_mask"] &= raw["action_valid"][:, None]
        status = "success" if success else "failed"
        filename = "episode_{:06d}_env{:03d}_{}.pt".format(episode_id, env_id, status)
        payload = {
            "schema_version": 1,
            "metadata": dict(metadata, env_id=env_id, episode_id=episode_id, success=success,
                             terminated_by_failure=failed,
                             chair_size=env._chair_size[env_id].cpu().tolist(),
                             env_origin=env.env_origins[env_id].cpu().tolist()),
            "rollout": raw,
            "labels": labels,
        }
        torch.save(payload, output / filename)
    return success, {
        "episode_id": episode_id, "env_id": env_id, "success": success,
        "steps": len(frames), "file": filename,
        "max_chair_downward_force": float((-raw["chair_force_world"][:, 2]).max()),
        "max_seat_robot_upward_force": float(raw["seat_robot_force_world"][:, 2].max()),
        "raw_contact_frames": raw["contact_raw"].sum(0).tolist(),
        "filtered_contact_frames": labels["contact_filtered"].sum(0).tolist(),
    }


def collect(args, options):
    checkpoint = Path(args.resume_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError("Teacher checkpoint does not exist: {}".format(checkpoint))
    output = (Path(options.output_dir).expanduser().resolve() if options.output_dir else
              Path(LEGGED_GYM_ROOT_DIR) / "logs" / "contact_rollouts" /
              datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    # Refuse to mix datasets or overwrite prior collection artifacts.
    output.mkdir(parents=True, exist_ok=False)
    cfg, train_cfg = task_registry.get_cfgs(args.task)
    cfg.env.test = True
    cfg.asset.chair.reset_mode = options.reset_mode
    if options.fixed_chair_size:
        cfg.asset.chair.random_size = False
    cfg.domain_rand.disturbance = False
    cfg.domain_rand.push_robots = False
    cfg.domain_rand.delay = False
    env = None
    summary = {"successes": 0, "completed": 0, "steps": 0, "episodes": []}
    try:
        env, cfg = task_registry.make_env(name=args.task, args=args, env_cfg=cfg)
        actor = ActorCritic(env.num_obs, env.num_privileged_obs, env.actor_history_length,
                            env.num_actions, **class_to_dict(train_cfg.policy)).to(env.device)
        state = torch.load(str(checkpoint), map_location=env.device)
        actor.load_state_dict(state["model_state_dict"])
        actor.eval()
        checkpoint_iteration = state.get("iter")
        del state
        obs, _ = env.reset()
        snapshot = SitDownSnapshot(env, options)
        env.rollout_observer = snapshot
        metadata = {
            "task": args.task, "checkpoint": str(checkpoint),
            "checkpoint_iteration": checkpoint_iteration, "dt": env.dt,
            "body_names": list(BODY_NAMES), "rigid_body_names": snapshot.body_names,
            "contact_objects": ["ground", "ground", "chair"],
            "frame_body_indices": snapshot.frame_indices,
            "foot_force_body_indices": snapshot.foot_indices,
            "seat_force_body_indices": snapshot.seat_indices,
            "chair_body_index": snapshot.chair_index,
            "frame_offsets_local": snapshot.offsets.cpu().tolist(),
            "quaternion_order": "xyzw", "rotation_6d": "rotation matrix columns x then y",
            "target_coordinates": "observation-time gravity-aligned base-yaw frame",
            "contact_definition": "anatomical frame pose; net-force + geometry support proxy, not pairwise collision points",
            "contact_state": {"0": "invalid", "1": "upcoming", "2": "maintained"},
            "elevation_source": "none" if options.no_elevation else "oracle plane + yaw-only seat box; no occlusion",
            "elevation_grid_shape": [17, 11],
            "alignment": "physical state and observation at t; teacher_action at t drives the NEXT transition; terminal action_valid=false",
            "tail_mask": "supervision_mask excludes invalid-action frames and unobserved negative futures",
            "collector_options": vars(options), "environment_config": class_to_dict(cfg),
        }
        with (output / "manifest.json").open("w") as stream:
            json.dump(metadata, stream, indent=2)
        buffers = [[] for _ in range(env.num_envs)]
        print("Saving contact-pose rollouts to {}".format(output), flush=True)
        with torch.no_grad():
            actions = actor.act_inference(obs)
            for step in range(options.max_steps):
                obs, _, _, _, _, _, _, _ = env.step(actions)
                # For surviving environments returned obs is at the hook's
                # physical state. Auto-reset obs/actions at terminals are masked.
                actions = actor.act_inference(obs)
                data = snapshot.latest
                done = data["done"]
                data["teacher_observation"] = obs.detach().to("cpu", copy=True)
                data["proprio_history"] = data["teacher_observation"][:, :-env.num_task_obs].clone()
                data["teacher_task_observation"] = data["teacher_observation"][:, -env.num_task_obs:].clone()
                data["teacher_action"] = actions.detach().to("cpu", copy=True)
                data["action_valid"] = ~done
                data["teacher_observation"][done] = 0
                data["proprio_history"][done] = 0
                data["teacher_task_observation"][done] = 0
                data["teacher_action"][done] = 0
                for env_id in range(env.num_envs):
                    buffers[env_id].append({key: value[env_id].clone() for key, value in data.items()})
                    if done[env_id]:
                        success, entry = save_episode(
                            buffers[env_id], env_id, summary["completed"], env, options, output, metadata)
                        summary["episodes"].append(entry)
                        summary["completed"] += 1
                        summary["successes"] += int(success)
                        buffers[env_id] = []
                        print("Episode {}: success={}, contacts={}, saved={}".format(
                            entry["episode_id"], success, entry["filtered_contact_frames"], entry["file"]), flush=True)
                        if summary["successes"] >= options.episodes:
                            break
                summary["steps"] = step + 1
                if summary["successes"] >= options.episodes:
                    break
        # Never mistake a max_steps-truncated episode for a complete trajectory.
        summary["discarded_partial_lengths"] = [len(buffer) for buffer in buffers]
        summary["requested_successes"] = options.episodes
        with (output / "summary.json").open("w") as stream:
            json.dump(summary, stream, indent=2)
        print("Collected {}/{} successful episodes from {} completed episodes.".format(
            summary["successes"], options.episodes, summary["completed"]), flush=True)
        return summary["successes"] >= options.episodes
    finally:
        if env is not None:
            env.rollout_observer = None
            if env.viewer is not None:
                env.gym.destroy_viewer(env.viewer)
            env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    args, options = collection_args()
    sys.exit(0 if collect(args, options) else 2)
