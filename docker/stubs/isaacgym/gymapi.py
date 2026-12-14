"""Minimal pure-Python stand-in for the `isaacgym.gymapi` math types.

Isaac Gym itself is only distributed after an NVIDIA developer login, so it is
not part of this image. This stub implements only `Vec3`, `Quat` and
`Transform` (the value types used by `utils/panda_fk.py`,
`utils/metrics_features_utils.get_franka_rpy` and their unit tests). It does
NOT provide a simulator: `grasp_evaluator`/`run_grasp_evaluation.py` still
need the real Isaac Gym.
"""


class Vec3:
    """3D vector with x, y, z attributes."""

    def __init__(self, x=0.0, y=0.0, z=0.0):
        """Store the components."""
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __repr__(self):
        """Return a readable representation."""
        return "Vec3(%g, %g, %g)" % (self.x, self.y, self.z)


class Quat:
    """Quaternion in Isaac Gym order (x, y, z, w)."""

    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        """Store the components."""
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.w = float(w)

    def __mul__(self, other):
        """Return the Hamilton product self * other."""
        x1, y1, z1, w1 = self.x, self.y, self.z, self.w
        x2, y2, z2, w2 = other.x, other.y, other.z, other.w
        return Quat(
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )

    def __repr__(self):
        """Return a readable representation."""
        return "Quat(%g, %g, %g, %g)" % (self.x, self.y, self.z, self.w)


class Transform:
    """Rigid transform with position `p` and rotation `r`."""

    def __init__(self, p=None, r=None):
        """Store position and rotation."""
        self.p = p if p is not None else Vec3()
        self.r = r if r is not None else Quat()
