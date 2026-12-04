"""CPU regression tests for geometry and hindsight labeling; no Isaac Gym."""

import math
import unittest

import torch

from legged_gym.datasets.contact_pose import (
    label_contact_poses, oracle_elevation, quat_apply, quat_mul,
    rotation_6d, sitdown_contact_evidence,
)


class ContactPoseTests(unittest.TestCase):
    def episode(self, length=12):
        root = torch.zeros(length, 13)
        root[:, 6] = 1
        positions = torch.zeros(length, 3, 3)
        quaternions = torch.zeros(length, 3, 4)
        quaternions[..., 3] = 1
        contact = torch.zeros(length, 3, dtype=torch.bool)
        return root, positions, quaternions, contact

    def test_future_maintained_filter_and_censored_tail(self):
        root, p, q, contact = self.episode()
        contact[4:8, 0] = True
        contact[1, 1] = True  # A one-frame collision is not a contact target.
        labels = label_contact_poses(root, p, q, contact, 0.1, 0.3, 2, 2)
        self.assertEqual(labels["target_state"][:, 0].tolist(),
                         [0, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0])
        self.assertFalse(labels["target_valid"][:, 1].any())
        self.assertTrue(labels["supervision_mask"][8, 1])
        self.assertFalse(labels["supervision_mask"][9:, 1].any())
        self.assertTrue(torch.all(labels["target_position_base_yaw"][~labels["target_valid"]] == 0))
        self.assertTrue(torch.all(labels["target_rotation_6d_base_yaw"][~labels["target_valid"]] == 0))
        self.assertAlmostEqual(labels["target_time_s"][1, 0].item(), 0.3, places=6)

    def test_next_contact_does_not_override_current_contact(self):
        root, p, q, contact = self.episode()
        contact[0:3, 0] = True
        contact[5:9, 0] = True
        p[5:, 0, 0] = 10
        labels = label_contact_poses(root, p, q, contact, 0.1, 1.0, 2)
        self.assertEqual(labels["target_source_step"][:9, 0].tolist(),
                         [0, 0, 0, 5, 5, 5, 5, 5, 5])
        self.assertEqual(labels["target_position_world"][2, 0, 0], 0)
        self.assertEqual(labels["target_position_world"][3, 0, 0], 10)

    def test_observation_time_base_frame_and_quaternion_sign(self):
        root, p, q, contact = self.episode()
        root[:, :3] = torch.tensor([10., 20., 1.])
        heading = torch.tensor([0., 0., math.sin(math.pi / 4), math.cos(math.pi / 4)])
        root[:, 3:7] = heading
        p[:, 0] = torch.tensor([10., 21., 0.])
        q[:, 0] = heading
        q[1::2, 0] *= -1  # Same orientation with opposite quaternion sign.
        contact[3:9, 0] = True
        labels = label_contact_poses(root, p, q, contact, 0.1, 0.5, 2)
        torch.testing.assert_close(labels["target_position_base_yaw"][0, 0],
                                   torch.tensor([1., 0., -1.]), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(labels["target_rotation_6d_base_yaw"][0, 0],
                                   torch.tensor([1., 0., 0., 0., 1., 0.]), atol=1e-5, rtol=1e-5)
        # World/base round-trip reconstructs target position and orientation.
        recovered = quat_apply(heading, labels["target_position_base_yaw"][0, 0]) + root[0, :3]
        torch.testing.assert_close(recovered, p[3, 0], atol=1e-5, rtol=1e-5)
        recovered_q = quat_mul(heading, labels["target_quaternion_base_yaw"][0, 0])
        torch.testing.assert_close(rotation_6d(recovered_q), rotation_6d(heading), atol=1e-5, rtol=1e-5)

    def test_episode_boundary_does_not_borrow_contact(self):
        first = self.episode(5)
        second = self.episode(5)
        second[3][:, 2] = True
        a = label_contact_poses(*first, dt=0.1, min_contact_steps=2)
        b = label_contact_poses(*second, dt=0.1, min_contact_steps=2)
        self.assertFalse(a["target_valid"].any())
        self.assertTrue(b["target_valid"][:, 2].all())

    def test_geometry_robot_support_and_chair_reaction_required_for_seating(self):
        p = torch.zeros(5, 3, 3)
        p[:, 2, 2] = 0.5
        foot_force = torch.zeros(5, 2, 3)
        foot_force[..., 2] = 20
        robot_force = torch.tensor([[0., 0., 100.]]).repeat(5, 1)
        chair_force = -robot_force.clone()
        chair = torch.zeros(5, 13)
        chair[:, 2] = 0.495
        chair[:, 6] = 1
        size = torch.tensor([[0.3, 0.3, 0.01]]).repeat(5, 1)
        robot_force[1] = 0  # Geometry alone does not establish contact.
        chair_force[4] = 0  # Robot self-collision is not seat support.
        p[2, 2, 0] = 1  # A nearby collision elsewhere is not seating.
        p[3, 2, 2] = 0.8
        contacts = sitdown_contact_evidence(p, foot_force, robot_force, chair_force, chair, size)
        self.assertEqual(contacts[:, 2].tolist(), [True, False, False, False, False])
        self.assertTrue(contacts[:, :2].all())

    def test_oracle_scan_rotated_box_and_base_height(self):
        root = torch.zeros(1, 13)
        root[:, 2] = 1
        root[:, 6] = 1
        chair = torch.zeros(1, 13)
        chair[:, 2] = 0.495
        chair[:, 5] = math.sin(math.pi / 4)
        chair[:, 6] = math.cos(math.pi / 4)
        size = torch.tensor([[0.2, 0.6, 0.01]])
        scan = oracle_elevation(root, chair, size, torch.tensor([[0.2, 0.], [0., 0.2]]))
        torch.testing.assert_close(scan[0, :, 2], torch.tensor([-0.5, -1.]))

    def test_reject_invalid_states(self):
        root, p, q, contact = self.episode()
        q[0, 0] = 0
        with self.assertRaises(ValueError):
            label_contact_poses(root, p, q, contact, 0.02)


if __name__ == "__main__":
    unittest.main()
