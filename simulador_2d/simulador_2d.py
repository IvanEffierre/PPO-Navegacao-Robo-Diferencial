import numpy as np


class Turtlebot2D:
    def __init__(self, dt=0.1, tolerance=0.3):
        self.dt = dt
        self.tolerance = tolerance
        self.max_steps = 500

        self.reset([
            (2.0, 0.0),
            (2.0, 2.0),
            (0.0, 2.0),
        ])

    def reset(self, goals, initial_pose=(0.0, 0.0, 0.0)):
        self.x, self.y, self.theta = initial_pose

        self.v = 0.0
        self.omega = 0.0

        self.last_action = np.zeros(2, dtype=np.float32)
        self.goals = np.asarray(goals, dtype=np.float32)
        self.goal_index = 0
        self.steps = 0
        self.done = False

        return self.observation()

    def observation(self):
        if self.goal_index >= len(self.goals):
            return np.zeros(11, dtype=np.float32)

        goal = self.goals[self.goal_index]

        dx = goal[0] - self.x
        dy = goal[1] - self.y

        distance = np.hypot(dx, dy)
        heading_error = np.arctan2(dy, dx) - self.theta
        heading_error = np.arctan2(
            np.sin(heading_error), np.cos(heading_error)
        )

        values = [
            self.v,
            0.0,
            self.omega,
            distance,
            np.cos(heading_error),
            np.sin(heading_error),
        ]

        # Próximo waypoint
        if self.goal_index + 1 < len(self.goals):
            next_goal = self.goals[self.goal_index + 1]
            ndx = next_goal[0] - self.x
            ndy = next_goal[1] - self.y

            next_distance = np.hypot(ndx, ndy)
            next_error = np.arctan2(ndy, ndx) - self.theta
            next_error = np.arctan2(
                np.sin(next_error), np.cos(next_error)
            )

            values.extend([
                next_distance,
                np.cos(next_error),
                np.sin(next_error),
            ])
        else:
            values.extend([0.0, 1.0, 0.0])

        values.extend(self.last_action.tolist())

        return np.asarray(values, dtype=np.float32)

    def step(self, raw_action):
        if self.done:
            raise RuntimeError("Episódio encerrado. Execute reset().")

        # Limitação da ação: [-1, 1]
        action = np.clip(raw_action, -1.0, 1.0)

        # Limitação da variação: máximo de 0,2 por chamada
        action = self.last_action + np.clip(
            action - self.last_action, -0.2, 0.2
        )

        self.last_action = action.copy()

        # Conversão para velocidades físicas
        self.v = float(action[0] * 0.65)
        self.omega = float(action[1] * 0.9)

        # Modelo cinemático diferencial
        self.x += self.v * np.cos(self.theta) * self.dt
        self.y += self.v * np.sin(self.theta) * self.dt
        self.theta += self.omega * self.dt

        self.theta = np.arctan2(
            np.sin(self.theta), np.cos(self.theta)
        )

        self.steps += 1

        # Verifica chegada ao waypoint atual
        goal = self.goals[self.goal_index]
        distance = np.hypot(goal[0] - self.x, goal[1] - self.y)

        if distance < self.tolerance:
            self.goal_index += 1

            if self.goal_index >= len(self.goals):
                self.done = True

        if self.steps >= self.max_steps:
            self.done = True

        return self.observation(), self.done


if __name__ == "__main__":
    robot = Turtlebot2D()

    print("Dimensão da observação:", len(robot.observation()))
    print("Observação inicial:", robot.observation())

    for i in range(5):
        obs, done = robot.step([0.5, 0.2])
        print(
            f"Passo {i + 1}: x={robot.x:.3f}, "
            f"y={robot.y:.3f}, theta={robot.theta:.3f}"
        )

    print("Dimensão final:", len(obs))
