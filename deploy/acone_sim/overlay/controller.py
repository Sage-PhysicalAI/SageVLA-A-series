"""Absolute joint targets with normalized hand openings. One call advances one control interval."""

import numpy as np


class CloseAssist:
    """Optional assist for a new close command. Stops on proximity/contact with another object."""

    def __init__(self, hand, fingers, body, cfg):
        self.body = body
        self.settings = cfg
        self.names = {joint.child_link.name for joint in fingers}
        self.ignore = self.names | {hand + "_camera_optical"}
        active = body.get_active_joints()
        self.drives = []
        q = body.get_qpos()
        for joint in fingers:
            index = active.index(joint)
            distance = max(0.0, float(q[index] - joint.drive_target[0]))
            cap = min(cfg.max_close_velocity_m_s, distance / cfg.initial_close_time_s)
            self.drives.append((joint, index, cap, float(joint.drive_velocity_target[0])))

    def update(self, contacts):
        for contact in contacts:
            if contact.points:
                pair = {b.entity.name for b in contact.bodies}
                if self.names.intersection(pair) and pair.difference(self.ignore):
                    self.stop()
                    return False
        q = self.body.get_qpos()
        for joint, index, cap, _ in self.drives:
            distance = max(0.0, float(q[index] - joint.drive_target[0]))
            joint.set_drive_velocity_target(-min(cap, distance / self.settings.remaining_close_time_s))
        return True

    def stop(self):
        for joint, _, _, velocity in self.drives:
            joint.set_drive_velocity_target(velocity)


def execute_action(env, action, control):
    q = np.asarray(action)
    if q.shape != (14,) or q.dtype.kind not in "fiu" or not np.isfinite(q).all():
        raise ValueError("Expected a vector of 14 finite real values")
    if not all(0 <= q[i] <= 1 for i in (6, 13)):
        raise ValueError("Both gripper openings must be between 0 and 1")
    robot, scene = env.robot, env.scene
    hz = control.control_hz
    ratio = 1.0 / (hz * scene.get_timestep())
    if ratio < 1:
        raise ValueError("Control frequency exceeds the physics rate")
    n = env.take_action_cnt
    count = round((n + 1) * ratio) - round(n * ratio)
    assists = []
    try:
        for side, command in zip(("left", "right"), q.reshape(2, 7), strict=True):
            getter = getattr(robot, "get_" + side + "_arm_jointState")
            origin = np.asarray(getter()[:6])
            limit = control.max_joint_delta_rad
            goal = origin + np.clip(command[:6] - origin, -limit, limit)
            speed = (goal - origin) * hz if control.velocity_feedforward else np.zeros(6)
            robot.set_arm_joints(goal, speed, side)
            opening = float(command[-1])
            closing = control.fast_close and opening == 0
            if closing:
                fingers = [entry[0] for entry in getattr(robot, side + "_gripper")]
                closing = fingers[0].drive_target[0] > 0
            robot.set_gripper(opening, side, gripper_eps=control.gripper_epsilon)
            if closing:
                assists.append(CloseAssist(side, fingers, getattr(robot, side + "_entity"), control))
        env.take_action_cnt = n + 1
        for _ in range(count):
            if assists:
                contacts = scene.get_contacts()
                assists = [item for item in assists if item.update(contacts)]
            # Both arms share one articulation.
            robot._entity_qf(robot.left_entity)
            scene.step()
            if env.check_success():
                env.eval_success = True
                break
    finally:
        for item in assists:
            item.stop()
