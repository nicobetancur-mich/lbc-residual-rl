import json
import math
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np


# Previously evaluated development routes.
STRAIGHT_ROUTES = [
    (220, 216),
    (217, 72),
    (41, 37),
    (249, 253),
    (188, 206),
    (195, 197),
    (209, 192),
    (4, 61),
    (223, 88),
    (230, 237),
]

TURN_ROUTES = [
    (13, 239),
    (209, 240),
    (230, 247),
    (214, 207),
    (11, 27),
    (110, 53),
    (191, 18),
    (14, 205),
    (180, 190),
    (210, 217),
]

TRAIN_ROUTES = STRAIGHT_ROUTES + TURN_ROUTES


class LBCResidualEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_path="runs/student_phase1_town01_clear/model-16.th",
        port=2000,
        residual_scale=0.5,
        max_steps=2000,
        routes=None,
        visual_features=False,
        structured_actions=False,
        junction_route_tracking=False,
        lane_reward_weight=0.5,
        invasion_penalty=2.0,
        lateral_lane_reward=False,
    ):
        super().__init__()

        self.structured_actions = structured_actions
        self.visual_features = visual_features
        self.junction_route_tracking = junction_route_tracking
        self.lane_reward_weight = lane_reward_weight
        self.invasion_penalty = invasion_penalty
        self.lateral_lane_reward = lateral_lane_reward
        self._junction_tracking_active = False
        self.visual_dim = 512 * 2 * 3
        self.visual_embedding = None
        self.feature_hook = None

        self.model_path = Path(model_path)
        self.residual_scale = residual_scale
        self.max_steps = max_steps
        self.routes = list(
            TRAIN_ROUTES if routes is None else routes
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(
                15 + self.visual_dim
                if self.visual_features else 15,
            ),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(
                3 if self.structured_actions else 10,
            ),
            dtype=np.float32,
        )

        from benchmark import make_suite

        self.env = make_suite(
            "StraightTown01-noweather",
            port=port,
            big_cam=False,
        )

        self.env.__enter__()

        try:
            self._load_student()
        except Exception:
            self.env.__exit__(None, None, None)
            raise

        self.agent = None
        self.steps = 0
        self.stuck_ticks = 0
        self.closed = False

    def _load_student(self):
        import torch

        from bird_view.models.image import (
            ImageAgent,
            ImagePolicyModelSS,
        )

        config_path = self.model_path.parent / "config.json"
        config = json.loads(config_path.read_text())

        self.model = ImagePolicyModelSS(
            **config["model_args"]
        )

        self.model.load_state_dict(
            torch.load(
                self.model_path,
                map_location="cpu",
            )
        )

        self.model.eval()
        self.model.requires_grad_(False)

        if self.visual_features:
            self.feature_hook = (
                self.model.conv.register_forward_hook(
                    self._capture_visual_features
                )
            )

        self.agent_class = ImageAgent
        self.agent_args = config["agent_args"]

    def _capture_visual_features(
        self, module, inputs, output
    ):
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            pooled = F.adaptive_avg_pool2d(
                output.detach(), (2, 3)
            )

            # Compress large activation magnitudes.
            pooled = torch.asinh(pooled)

            self.visual_embedding = (
                pooled.flatten(1)
                .squeeze(0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

    def _get_policy_observation(self):
        self.visual_embedding = None
        self.observations = self.env.get_observations()

        (
            self.targets,
            self.model_pred,
            self.pixel_pred,
        ) = self.agent.predict_waypoints(
            self.observations
        )

        speed = np.linalg.norm(
            self.observations["velocity"]
        )

        command = int(
            self.observations["command"]
        )

        one_hot = np.eye(
            4, dtype=np.float32
        )[command - 1]

        obs = np.concatenate([
            self.targets[1:].flatten(),
            [speed],
            one_hot,
        ]).astype(np.float32)

        if self.visual_features:
            if self.visual_embedding is None:
                raise RuntimeError(
                    "Visual feature hook did not execute."
                )

            if self.visual_embedding.shape != (
                self.visual_dim,
            ):
                raise RuntimeError(
                    f"Unexpected feature shape: "
                    f"{self.visual_embedding.shape}"
                )

            obs = np.concatenate([
                obs,
                self.visual_embedding,
            ]).astype(np.float32)

        if not np.isfinite(obs).all():
            raise RuntimeError(
                "Non-finite LBC observation detected."
            )

        return obs

    def _distance_to_goal(self):
        return float(
            self.env._local_planner.distance_to_goal
        )


    def _route_geometry_error(self):
        """
        Measure vehicle deviation from the intended global route.

        Uses the original LocalPlannerNew route, not the
        nearest CARLA driving-lane waypoint.

        Positive signed CTE = left of route.
        Negative signed CTE = right of route.
        """

        route_xy = getattr(self, "_route_xy", None)

        if route_xy is None or len(route_xy) < 2:
            return {
                "route_cte": 0.0,
                "route_signed_cte": 0.0,
                "route_inside_cte": 0.0,
                "route_outside_cte": 0.0,
                "route_turn_sign": 0,
                "route_segment_index": -1,
            }

        location = self.env._player.get_location()
        position = np.array(
            [location.x, location.y],
            dtype=float,
        )

        previous = self._route_segment_idx

        # Search locally around the previous segment.
        # This prevents matching a geographically nearby
        # but topologically unrelated part of the route.
        start = max(0, previous - 1)
        end = min(len(route_xy) - 1, previous + 21)

        best_distance = float("inf")
        best_index = previous
        best_signed = 0.0

        for i in range(start, end):

            a = route_xy[i]
            b = route_xy[i + 1]

            segment = b - a
            length_sq = float(np.dot(segment, segment))

            if length_sq < 1e-10:
                continue

            t = np.clip(
                np.dot(position - a, segment) / length_sq,
                0.0,
                1.0,
            )

            projection = a + t * segment
            error = position - projection

            distance = float(np.linalg.norm(error))

            tangent = segment / np.sqrt(length_sq)

            # 2D cross product: positive means left
            # of the direction of travel.
            signed = float(
                tangent[0] * error[1]
                - tangent[1] * error[0]
            )

            if distance < best_distance:
                best_distance = distance
                best_index = i
                best_signed = signed

        self._route_segment_idx = max(
            previous,
            best_index,
        )

        # Estimate local turn direction from consecutive
        # route segments.
        turn_sign = 0

        if best_index + 2 < len(route_xy):

            v1 = route_xy[best_index + 1] - route_xy[best_index]
            v2 = route_xy[best_index + 2] - route_xy[best_index + 1]

            cross = v1[0] * v2[1] - v1[1] * v2[0]
            dot = float(np.dot(v1, v2))

            turn_angle = math.atan2(cross, dot)

            if abs(turn_angle) > math.radians(3.0):
                turn_sign = 1 if turn_angle > 0 else -1

        inside_cte = (
            max(0.0, best_signed * turn_sign)
            if turn_sign != 0 else 0.0
        )

        outside_cte = (
            max(0.0, -best_signed * turn_sign)
            if turn_sign != 0 else 0.0
        )

        return {
            "route_cte": best_distance,
            "route_signed_cte": best_signed,
            "route_inside_cte": inside_cte,
            "route_outside_cte": outside_cte,
            "route_turn_sign": turn_sign,
            "route_segment_index": self._route_segment_idx,
        }

    def _lane_errors(self):
        import carla

        transform = self.env._player.get_transform()

        waypoint = self.env._map.get_waypoint(
            transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )

        self._junction_tracking_active = False

        # Diagnostic information. Does not affect control or reward.
        debug = {
            "lane_error_reason": "unknown",
            "waypoint_found": waypoint is not None,
            "waypoint_is_junction": (
                bool(waypoint.is_junction)
                if waypoint is not None else False
            ),
            "waypoint_road_id": (
                waypoint.road_id if waypoint is not None else None
            ),
            "waypoint_lane_id": (
                waypoint.lane_id if waypoint is not None else None
            ),
            "checkpoint_exists": False,
            "checkpoint_waypoint_exists": False,
            "reference_x": None,
            "reference_y": None,
            "reference_yaw": None,
            "reference_road_id": None,
            "reference_lane_id": None,
            "debug_dx": None,
            "debug_dy": None,
        }

        self._lane_error_debug = debug

        if waypoint is None:
            debug["lane_error_reason"] = "waypoint_missing"
            return 0.0, 0.0, 0.0

        if waypoint.is_junction:
            if not self.junction_route_tracking:
                debug["lane_error_reason"] = (
                    "junction_tracking_disabled"
                )
                return 0.0, 0.0, 0.0

            checkpoint = getattr(
                self.env._local_planner,
                "checkpoint",
                None,
            )

            debug["checkpoint_exists"] = checkpoint is not None

            checkpoint_waypoint = (
                checkpoint[0]
                if checkpoint is not None and len(checkpoint) > 0
                else None
            )

            debug["checkpoint_waypoint_exists"] = (
                checkpoint_waypoint is not None
            )

            if checkpoint_waypoint is None:
                debug["lane_error_reason"] = "checkpoint_missing"
                return 0.0, 0.0, 0.0

            reference_waypoint = checkpoint_waypoint
            self._junction_tracking_active = True
            debug["lane_error_reason"] = "junction_tracking"

        else:
            reference_waypoint = waypoint
            debug["lane_error_reason"] = "normal_lane"

        road_transform = reference_waypoint.transform

        debug["reference_x"] = float(
            road_transform.location.x
        )
        debug["reference_y"] = float(
            road_transform.location.y
        )
        debug["reference_yaw"] = float(
            road_transform.rotation.yaw
        )
        debug["reference_road_id"] = reference_waypoint.road_id
        debug["reference_lane_id"] = reference_waypoint.lane_id

        dx = (
            transform.location.x
            - road_transform.location.x
        )

        dy = (
            transform.location.y
            - road_transform.location.y
        )

        debug["debug_dx"] = float(dx)
        debug["debug_dy"] = float(dy)

        yaw = math.radians(
            road_transform.rotation.yaw
        )

        signed_cross_track = (
            -math.sin(yaw) * dx
            + math.cos(yaw) * dy
        )

        heading_error = (
            transform.rotation.yaw
            - road_transform.rotation.yaw
        )

        heading_error = (
            heading_error + 180.0
        ) % 360.0 - 180.0

        heading_error = math.radians(
            heading_error
        )

        cross_track = math.hypot(dx, dy)

        debug["debug_signed_cross_track"] = float(
            signed_cross_track
        )

        return (
            cross_track,
            signed_cross_track,
            abs(heading_error),
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        from bird_view.utils import carla_utils as cu

        options = options or {}

        if "route" in options:
            start, target = options["route"]
        else:
            index = self.np_random.integers(
                len(self.routes)
            )
            start, target = self.routes[index]

        self.route = (int(start), int(target))

        self.env.seed = 2019

        self.env.init(
            start=int(start),
            target=int(target),
            weather=cu.PRESET_WEATHERS[1],
        )

        # Preserve the complete intended route geometry.
        route = self.env._local_planner._route

        self._route_xy = np.array([
            [
                node.transform.location.x,
                node.transform.location.y,
            ]
            for node, command in route
        ], dtype=float)

        self._route_segment_idx = 0

        # Reset the stateful PID controllers
        # by creating a fresh agent each episode.
        self.agent = self.agent_class(
            model=self.model,
            **self.agent_args,
        )

        self.steps = 0
        self.stuck_ticks = 0

        # Match the original benchmark's first tick.
        self.env.tick()

        obs = self._get_policy_observation()

        self.previous_distance = (
            self._distance_to_goal()
        )

        self.initial_route_distance = max(
            self.previous_distance, 1e-6
        )

        self.previous_lights_ran = (
            self.env.traffic_tracker.total_lights_ran
        )

        self.previous_invasion_frame = (
            self.env._invaded_frame_number
        )

        info = {
            "route": self.route,
            "distance_to_goal": self.previous_distance,
        }

        return obs, info

    def step(self, action):

        action = np.clip(
            np.asarray(action, dtype=np.float32),
            -1.0,
            1.0,
        )

        if self.structured_actions:
            from residual_rl.structured_actions import (
                structured_residual,
            )

            residual = structured_residual(
                self.targets,
                action,
            )

        else:
            residual = (
                action.reshape(5, 2)
                * self.residual_scale
            )

        refined = self.agent.refine_waypoints(
            self.targets,
            residual,
        )

        control = self.agent.waypoints_to_control(
            refined,
            self.observations,
            self.model_pred,
        )

        # Apply action before advancing simulation.
        self.env.apply_control(control)
        self.env.tick()

        self.steps += 1

        velocity = self.env._player.get_velocity()

        speed = math.sqrt(
            velocity.x**2
            + velocity.y**2
            + velocity.z**2
        )

        # Route progress.
        distance = self._distance_to_goal()

        progress = np.clip(
            self.previous_distance - distance,
            -5.0,
            5.0,
        )

        self.previous_distance = distance

        cross_track, signed_cross_track, heading_error = (
            self._lane_errors()
        )

        route_geometry = self._route_geometry_error()

        lateral_error = (
            abs(signed_cross_track)
            if self.lateral_lane_reward
            else cross_track
        )

        # Physical straight-line distance to destination.
        location = self.env._player.get_location()
        target_location = self.env._target_pose.location

        euclidean_goal_distance = location.distance(
            target_location
        )

        route_distance_traveled = (
            self.initial_route_distance - distance
        )

        if self.initial_route_distance > 1e-6:
            route_completion = np.clip(
                route_distance_traveled
                / self.initial_route_distance,
                0.0,
                1.0,
            )
        else:
            route_completion = 1.0 if self.env.is_success() else 0.0

        # Detect new events, rather than penalizing
        # the same latched event on every tick.
        invasion_frame = (
            self.env._invaded_frame_number
        )

        new_invasion = (
            invasion_frame
            != self.previous_invasion_frame
            and invasion_frame >= 0
        )

        self.previous_invasion_frame = invasion_frame

        lights_ran = (
            self.env.traffic_tracker.total_lights_ran
        )

        new_red_lights = max(
            0, lights_ran - self.previous_lights_ran
        )

        self.previous_lights_ran = lights_ran

        # Stuck vehicle detection.
        if speed < 0.1 and control.throttle > 0.2:
            self.stuck_ticks += 1
        else:
            self.stuck_ticks = 0

        stuck = self.stuck_ticks >= 30

        rotation = (
            self.env._player.get_transform().rotation
        )

        rollover = (
            abs(rotation.roll) > 60.0
            or abs(rotation.pitch) > 60.0
        )

        collision = bool(self.env.collided)

        failed = collision or rollover or stuck

        timeout = (
            self.env.timestamp_active
            >= self.env._timeout
            or self.env._tick >= 10000
        )

        success = (
            self.env.is_success()
            and not failed
            and not timeout
        )

        terminated = bool(failed or success)

        truncated = bool(
            not terminated
            and (
                timeout
                or self.steps >= self.max_steps
            )
        )

        reward_terms = {
            "progress": 1.0 * float(progress),
            "lane": -self.lane_reward_weight * min(lateral_error, 5.0),
            "heading": -0.1 * heading_error,
            "residual": -0.05 * float(
                np.mean(action**2)
            ),
            "invasion": -self.invasion_penalty * int(new_invasion),
            "red_light": -10.0 * new_red_lights,
            "failure": -150.0 * int(failed),
            "success": 100.0 * int(success),
        }

        reward = float(sum(reward_terms.values()))

        obs = self._get_policy_observation()

        transform = self.env._player.get_transform()
        location = transform.location

        info = {
            "route": self.route,
            "success": bool(success),
            "collision": collision,
            "collision_event": self.env._collision_event,
            "rollover": rollover,
            "stuck": stuck,
            "timeout": bool(timeout),
            "distance_to_goal": distance,
            "route_distance_remaining": distance,
            "route_distance_traveled": route_distance_traveled,
            "route_completion": float(route_completion),
            "euclidean_goal_distance": float(
                euclidean_goal_distance
            ),
            "speed": speed,
            "cross_track": cross_track,
            "lateral_error": lateral_error,
            "signed_cross_track": signed_cross_track,
            "heading_error": heading_error,
            **route_geometry,
            "junction_tracking_active": self._junction_tracking_active,
            "junction_cross_track": (
                cross_track if self._junction_tracking_active else 0.0
            ),
            **self._lane_error_debug,
            "reward_terms": reward_terms,
            "steer": float(control.steer),
            "throttle": float(control.throttle),
            "brake": float(control.brake),
            "x": float(location.x),
            "y": float(location.y),
            "yaw": float(transform.rotation.yaw),
        }

        return (
            obs,
            reward,
            terminated,
            truncated,
            info,
        )

    def close(self):
        if not self.closed:
            if self.feature_hook is not None:
                self.feature_hook.remove()
                self.feature_hook = None
            self.env.__exit__(None, None, None)
            self.closed = True
