#!/usr/bin/env python3
"""
RoboRAN PPO -> Kobuki (ROS 2 Jazzy / Gazebo).

Fail-closed controller: it publishes zero velocity until a compatible PPO
policy has been extracted from the SKRL checkpoint and at least two waypoints
have been supplied.

This loader supports common SKRL state-dict layouts containing a feed-forward
11 -> 32 -> 32 -> 2 Gaussian-policy mean network. It deliberately raises an
error rather than guessing if the checkpoint layout differs.
"""
import math
import re
from typing import Dict, List, Tuple

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
import torch
from torch import nn


CHECKPOINT = (
    "/home/ivan/projetos/roboran/entrega_final/modelos_ppo/"
    "navbench_models/Turtlebot2_GoThroughPositions_skrl/"
    "checkpoints/best_agent.pt"
)


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def natural_key(value: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", value)]


class PolicyMLP(nn.Module):
    """ELU MLP whose output is the Gaussian policy mean."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(11, 32),
            nn.ELU(),
            nn.Linear(32, 32),
            nn.ELU(),
            nn.Linear(32, 2),
        )

    def forward(self, obs):
        return self.layers(obs)


def find_policy_state(checkpoint) -> Dict[str, torch.Tensor]:
    """Find a likely policy state_dict without silently selecting the critic."""
    candidates = []
    if isinstance(checkpoint, dict):
        for key in ("policy", "policy_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                candidates.append((key, value))
        models = checkpoint.get("models")
        if isinstance(models, dict):
            for key in ("policy", "actor"):
                value = models.get(key)
                if isinstance(value, dict):
                    candidates.append((f"models.{key}", value))

        # Some SKRL checkpoints store model names at the top level.
        for key, value in checkpoint.items():
            if isinstance(value, dict) and ("policy" in str(key).lower()
                                             or "actor" in str(key).lower()):
                candidates.append((str(key), value))

    for name, state in candidates:
        tensors = {k: v for k, v in state.items()
                   if isinstance(v, torch.Tensor)}
        if any(v.ndim == 2 and v.shape[1] == 11 for v in tensors.values()):
            return tensors

    # A raw state_dict is also accepted if it has an 11-input layer.
    if isinstance(checkpoint, dict):
        tensors = {k: v for k, v in checkpoint.items()
                   if isinstance(v, torch.Tensor)}
        if any(v.ndim == 2 and v.shape[1] == 11 for v in tensors.values()):
            return tensors

    raise RuntimeError(
        "Não encontrei um state_dict da política com entrada de 11 dimensões. "
        "O checkpoint pode usar outro formato ou uma política categórica."
    )


def extract_mlp_weights(state: Dict[str, torch.Tensor]):
    """
    Extract a linear chain 11->32->32->2. Selects layers by compatible shapes,
    not by assumed parameter names. Ambiguity is treated as an error.
    """
    matrices = [(k, v.detach().cpu()) for k, v in state.items()
                if k.endswith("weight") and v.ndim == 2]
    matrices = [(k, v) for k, v in matrices
                if tuple(v.shape) in ((32, 11), (32, 32), (2, 32))]
    first = [(k, v) for k, v in matrices if tuple(v.shape) == (32, 11)]
    middle = [(k, v) for k, v in matrices if tuple(v.shape) == (32, 32)]
    last = [(k, v) for k, v in matrices if tuple(v.shape) == (2, 32)]
    if len(first) != 1 or len(middle) != 1 or len(last) != 1:
        raise RuntimeError(
            "Não foi possível identificar inequivocamente as três camadas "
            "11->32->32->2 da política. Camadas encontradas: "
            + ", ".join(f"{k}:{tuple(v.shape)}" for k, v in matrices)
        )

    chosen = [first[0], middle[0], last[0]]
    result = []
    for key, weight in chosen:
        bias_key = key[:-6] + "bias"
        if bias_key not in state:
            raise RuntimeError(f"Bias ausente para a camada {key}")
        result.append((weight, state[bias_key].detach().cpu()))
    return result


def load_policy(path: str):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = find_policy_state(checkpoint)
    layers = extract_mlp_weights(state)
    model = PolicyMLP()
    linear_layers = [model.layers[0], model.layers[2], model.layers[4]]
    with torch.no_grad():
        for layer, (weight, bias) in zip(linear_layers, layers):
            if layer.weight.shape != weight.shape or layer.bias.shape != bias.shape:
                raise RuntimeError("Dimensões do checkpoint não correspondem à MLP.")
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
    model.eval()
    return model


class PpoKobukiNode(Node):
    def __init__(self):
        super().__init__("roboran_ppo_kobuki")

        self.declare_parameter("checkpoint", CHECKPOINT)
        self.declare_parameter("waypoints", [])
        self.declare_parameter("linear_scale", 0.45)
        self.declare_parameter("angular_scale", 0.9)
        self.declare_parameter("control_hz", 10.0)
        self.declare_parameter("goal_tolerance", 0.10)
        self.declare_parameter("max_linear_command", 0.12)
        self.declare_parameter("max_angular_command", 0.35)

        raw_waypoints = list(self.get_parameter("waypoints").value)
        if len(raw_waypoints) < 4 or len(raw_waypoints) % 2:
            self.waypoints: List[Tuple[float, float]] = []
            self.get_logger().error(
                "Configure waypoints como [x1,y1,x2,y2,...], com pelo menos "
                "dois pontos. O robô permanecerá parado."
            )
        else:
            self.waypoints = [
                (float(raw_waypoints[i]), float(raw_waypoints[i + 1]))
                for i in range(0, len(raw_waypoints), 2)
            ]

        self.pose = None
        self.yaw = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.previous_actions = (0.0, 0.0)
        self.goal_index = 0
        self.model = None

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.odom_sub = self.create_subscription(
            Odometry, "/odom", self.odom_callback, 10
        )

        try:
            path = self.get_parameter("checkpoint").value
            self.model = load_policy(path)
            self.get_logger().info(f"Política PPO carregada: {path}")
        except Exception as exc:
            self.get_logger().error(f"PPO NÃO CARREGADO: {exc}")
            self.get_logger().error("Controle bloqueado; /cmd_vel ficará zerado.")

        hz = float(self.get_parameter("control_hz").value)
        self.timer = self.create_timer(1.0 / max(hz, 1.0), self.control_loop)
        self.get_logger().info("Nó iniciado. Sem política/waypoints não haverá movimento.")

    def odom_callback(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.pose = (p.x, p.y)
        # Yaw from quaternion.
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.yaw = math.atan2(siny, cosy)

        # nav_msgs/Odometry twist is expressed in child_frame_id (base_footprint).
        self.vx = msg.twist.twist.linear.x
        self.vy = msg.twist.twist.linear.y
        self.wz = msg.twist.twist.angular.z

    def publish_stop(self):
        self.cmd_pub.publish(Twist())
        self.previous_actions = (0.0, 0.0)

    def control_loop(self):
        if self.model is None or self.pose is None or len(self.waypoints) < 2:
            self.publish_stop()
            return

        x, y = self.pose
        gx, gy = self.waypoints[self.goal_index]
        dx, dy = gx - x, gy - y
        distance = math.hypot(dx, dy)

        tolerance = float(self.get_parameter("goal_tolerance").value)
        if distance <= tolerance:
            self.goal_index = (self.goal_index + 1) % len(self.waypoints)
            gx, gy = self.waypoints[self.goal_index]
            dx, dy = gx - x, gy - y
            distance = math.hypot(dx, dy)

        next_index = (self.goal_index + 1) % len(self.waypoints)
        ngx, ngy = self.waypoints[next_index]

        heading_error = wrap_angle(math.atan2(dy, dx) - self.yaw)
        next_error = wrap_angle(math.atan2(ngy - y, ngx - x) - self.yaw)
        next_distance = math.hypot(ngx - x, ngy - y)

        # Exact task layout documented in GoThroughPositions:
        # body vx, body vy, body wz, current distance, cos/sin heading error,
        # next distance, cos/sin next heading error, previous raw actions.
        obs = torch.tensor([[
            self.vx, self.vy, self.wz,
            distance, math.cos(heading_error), math.sin(heading_error),
            next_distance, math.cos(next_error), math.sin(next_error),
            self.previous_actions[0], self.previous_actions[1],
        ]], dtype=torch.float32)

        with torch.no_grad():
            action = self.model(obs)[0].cpu().numpy()

        # Deterministic Gaussian-policy mean, clipped to training action range.
        a_linear = max(-1.0, min(1.0, float(action[0])))
        a_angular = max(-1.0, min(1.0, float(action[1])))
        self.previous_actions = (a_linear, a_angular)

        linear = a_linear * float(self.get_parameter("linear_scale").value)
        angular = a_angular * float(self.get_parameter("angular_scale").value)

        # Conservative initial physical limits for the first Gazebo trial.
        linear_limit = float(self.get_parameter("max_linear_command").value)
        angular_limit = float(self.get_parameter("max_angular_command").value)
        cmd = Twist()
        cmd.linear.x = max(-linear_limit, min(linear_limit, linear))
        cmd.angular.z = max(-angular_limit, min(angular_limit, angular))
        self.cmd_pub.publish(cmd)

        self.get_logger().info(
            f"goal={self.goal_index} dist={distance:.3f} "
            f"action=({a_linear:.3f},{a_angular:.3f}) "
            f"cmd=({cmd.linear.x:.3f},{cmd.angular.z:.3f})",
            throttle_duration_sec=1.0,
        )


def main(args=None):
    rclpy.init(args=args)
    node = PpoKobukiNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
