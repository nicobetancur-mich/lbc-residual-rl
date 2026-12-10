"""Exercise the actual Phase I projector without starting CARLA."""
from types import SimpleNamespace as NS
import numpy as np
from residual_rl.carla_env import LBCResidualEnv
from residual_rl.phase2_env import route_lane_penalty
from residual_rl.structured_actions import structured_residual


def project(route, point):
    env = object.__new__(LBCResidualEnv)
    env._route_xy = np.array(route, dtype=float)
    env._route_segment_idx = 0
    env.env = NS(_player=NS(get_location=lambda: NS(x=point[0], y=point[1])))
    return env._route_geometry_error()


def main():
    for point, expected in [((5, 2), 2), ((5, -2), 2), ((5, 0), 0), ((12, 0), 2)]:
        g = project([(0,0),(10,0)], point)
        assert np.isclose(g['route_cte'], expected), g
        assert np.isclose(route_lane_penalty(g, .5), -.5*expected), g
    g = project([(0,0),(10,0),(10,10)], (8,2))
    assert np.isclose(g['route_cte'], 2), g
    assert np.isclose(g['route_inside_cte'], 2), g
    assert project([(0,0),(10,0)], (5,2))['route_signed_cte'] > 0 # right in CARLA XY
    assert route_lane_penalty(project([(0,0),(10,0)],(5,20)),.5) == -2.5
    for route in ([], [(0,0)], [(0,0),(0,0)]):
        try:
            route_lane_penalty(project(route,(1,1)),.5)
        except RuntimeError:
            pass
        else:
            raise AssertionError('Invalid geometry accepted')
    targets = np.arange(12,dtype=float).reshape(6,2)
    assert np.array_equal(structured_residual(targets,np.zeros(3)),np.zeros((5,2)))
    print('PASS: straight, turn, sign, clipping, invalid geometry, zero structured residual')

if __name__ == '__main__':
    main()
