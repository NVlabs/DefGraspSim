"""Headless DefGraspSim input-pipeline demo (no Isaac Gym).

Runs the parts of the DefGraspSim workflow (examples/example.md) that do not
need the Isaac Gym simulator:

1. build a rectangular-prism surface mesh (the paper's "rectangle" example),
2. tetrahedralize it with fTetWild and convert it with `mesh_to_tet.py`
   to the Isaac Gym `.tet` format,
3. sample antipodal Panda grasps with the bundled `graspsampling` package,
   filter them for collisions / empty closing region and write
   `<object>_grasps.h5` with the `poses` dataset expected by
   `grasp_evaluator`,
4. evaluate the Isaac-Gym-free metric code of the repository on the tet mesh
   (`get_global_deformation_metrics`, `get_strain_energy_of_element`,
   `get_franka_rpy`) against analytic values.

Environment variables: DEMO_OUT (output dir, default: a new temp dir),
DEMO_GRASPS (number of sampled candidates, default 400), DEMO_SEED (default 0),
FTETWILD (path of FloatTetwild_bin).
"""

import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import h5py
import numpy as np
import trimesh

from graspsampling import collision, hands, sampling

import mesh_to_tet
import utils.metrics_features_utils as mfu
import utils.tet_based_metrics as tbm
from isaacgym import gymapi

EXTENTS = np.array([0.10, 0.04, 0.03])  # rectangular prism, metres
GRIPPER_DIR = os.environ.get("PANDA_GRIPPER_DIR", "/opt/panda_gripper")


def log(msg):
    """Print a demo log line."""
    print("[demo] " + msg, flush=True)


def read_tet(path):
    """Read an Isaac Gym .tet file into (vertices, tets)."""
    verts, tets = [], []
    with open(path) as handle:
        for line in handle:
            if line.startswith("v "):
                verts.append([float(v) for v in line.split()[1:4]])
            elif line.startswith("t "):
                tets.append([int(v) for v in line.split()[1:5]])
    return np.array(verts), np.array(tets)


def tet_volumes(verts, tets):
    """Signed volumes of all tetrahedra."""
    p0, p1, p2, p3 = (verts[tets[:, i]] for i in range(4))
    return np.einsum("ij,ij->i", p0 - p3, np.cross(p1 - p3, p2 - p3)) / 6.0


def step_mesh(out_dir):
    """Surface mesh -> fTetWild .mesh -> .tet; return (verts, tets, checks)."""
    stl = os.path.join(out_dir, "rectangle.stl")
    msh = os.path.join(out_dir, "rectangle.mesh")
    tet = os.path.join(out_dir, "rectangle.tet")
    box = trimesh.creation.box(extents=EXTENTS)
    box = box.subdivide().subdivide()
    box.export(stl)
    log("surface mesh: %d vertices, %d faces -> %s" % (len(box.vertices), len(box.faces), stl))

    ftw = os.environ.get("FTETWILD", "FloatTetwild_bin")
    cmd = [ftw, "-i", stl, "-o", msh, "--max-threads", "3", "-l", "0.1", "--level", "0"]
    log("running: " + " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True, check=False)
    if proc.returncode != 0 or not os.path.exists(msh):
        print(proc.stdout[-3000:])
        raise RuntimeError("fTetWild failed with code %d" % proc.returncode)

    mesh_to_tet.convert_mesh_to_tet(msh, tet)
    verts, tets = read_tet(tet)
    vols = tet_volumes(verts, tets)
    total = np.abs(vols).sum()
    expected = float(np.prod(EXTENTS))
    rel = abs(total - expected) / expected
    log(".tet: %d nodes, %d tets, volume %.4e m^3 (box %.4e, rel. err %.2e), "
        "min |tet vol| %.2e" % (len(verts), len(tets), total, expected, rel,
                                 np.abs(vols).min()))
    ok = len(tets) > 0 and rel < 0.01 and np.all(np.abs(vols) > 0)
    return verts, tets, box, ok


def step_grasps(box, out_dir, n_candidates):
    """Sample antipodal Panda grasps, filter them and write <object>_grasps.h5."""
    gripper = hands.PandaGripper(
        configuration=0.04,
        finger_mesh_filename=os.path.join(GRIPPER_DIR, "finger.stl"),
        palm_mesh_filename=os.path.join(GRIPPER_DIR, "hand.stl"),
    )
    sampler = sampling.AntipodalSampler(gripper, box, friction_cone=0.0,
                                        number_of_orientations=6)
    poses = np.asarray(sampler.sample(n_candidates)["poses"])
    in_coll = collision.in_collision_with_gripper(gripper, box, poses=poses)
    nonempty = collision.check_gripper_nonempty(gripper, box, poses=poses)
    keep = (~in_coll) & nonempty
    good = poses[keep]
    log("antipodal sampler: %d candidates, %d collision-free, %d non-empty closing "
        "region, %d kept" % (len(poses), int((~in_coll).sum()), int(nonempty.sum()), len(good)))
    h5_path = os.path.join(out_dir, "rectangle_grasps.h5")
    with h5py.File(h5_path, "w") as handle:
        handle.create_dataset("poses", data=good)
    with h5py.File(h5_path, "r") as handle:
        shape = handle["poses"].shape
    qnorm = np.linalg.norm(good[:, 3:7], axis=1) if len(good) else np.array([0.0])
    log("wrote %s: poses %s [px py pz w x y z], |q| in [%.6f, %.6f]"
        % (h5_path, shape, qnorm.min(), qnorm.max()))
    ok = len(good) >= 10 and shape[1] == 7 and np.allclose(qnorm, 1.0, atol=1e-6)

    # Panda joint RPY targets, computed as grasp_evaluator does for each grasp.
    rpys = []
    for pose in good[:5]:
        quat = gymapi.Quat(pose[4], pose[5], pose[6], pose[3])
        _, rpy = mfu.get_franka_rpy(quat)
        rpys.append(rpy)
    if rpys:
        log("get_franka_rpy for first grasps (ZYX, rad): "
            + "; ".join(np.array2string(r, precision=3) for r in rpys))
    ok = ok and all(np.all(np.isfinite(r)) for r in rpys)
    return ok


def step_metrics(verts, tets):
    """Check the Isaac-Gym-free metric code against analytic values."""
    ok = True
    rng = np.random.default_rng(0)
    # 1) Pure rigid motion: deformation metrics must be ~0.
    rot = trimesh.transformations.random_rotation_matrix(rng.random(3))[:3, :3]
    moved = verts @ rot.T + np.array([0.05, -0.02, 0.3])
    mean_d, max_d, _ = mfu.get_global_deformation_metrics(verts.copy(), moved.copy())
    log("rigid motion: mean/max deformation %.2e / %.2e m (expected 0)" % (mean_d, max_d))
    ok = ok and max_d < 1e-9

    # 2) Uniform 10%% squeeze along x followed by a rigid motion.
    squeezed = verts.copy()
    centre = verts.mean(axis=0)
    squeezed[:, 0] = centre[0] + 0.9 * (verts[:, 0] - centre[0])
    squeezed = squeezed @ rot.T + np.array([0.0, 0.1, 0.0])
    mean_d, max_d, _ = mfu.get_global_deformation_metrics(verts.copy(), squeezed)
    # The metric removes a best-fit (Kabsch) rigid motion, which absorbs a small part
    # of the squeeze when the node cloud is not exactly symmetric: allow 5%.
    expected = 0.1 * np.abs(verts[:, 0] - centre[0]).max()
    log("10%% x-squeeze + rigid motion: max deformation %.4e m (expected ~%.4e)"
        % (max_d, expected))
    ok = ok and abs(max_d - expected) / expected < 0.05

    # 3) Strain energy of a uniaxial stress state sigma_xx = s on every tet:
    #    U = V * s^2 / (2 E).
    youngs, sxx = 2e5, 1e3
    zero = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    stress = SimpleNamespace(x=SimpleNamespace(x=sxx, y=0.0, z=0.0), y=zero, z=zero)
    particles = np.hstack([verts, np.zeros((len(verts), 1))])
    energy = sum(tbm.get_strain_energy_of_element(stress, t, particles, youngs)[0]
                 for t in tets)
    expected_u = float(np.prod(EXTENTS)) * sxx ** 2 / (2 * youngs)
    log("strain energy (sigma_xx=%.0f Pa, E=%.0e Pa): %.6e J (analytic %.6e J)"
        % (sxx, youngs, energy, expected_u))
    ok = ok and abs(energy - expected_u) / expected_u < 0.01
    return ok


def main():
    """Run all steps and print the result line."""
    np.random.seed(int(os.environ.get("DEMO_SEED", "0")))
    out_dir = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="defgraspsim_")
    os.makedirs(out_dir, exist_ok=True)
    log("output directory: " + out_dir)
    results = {}
    verts, tets, box, results["mesh"] = step_mesh(out_dir)
    results["grasps"] = step_grasps(box, out_dir, int(os.environ.get("DEMO_GRASPS", "400")))
    results["metrics"] = step_metrics(verts, tets)
    for name, passed in results.items():
        log("check %-8s %s" % (name, "PASS" if passed else "FAIL"))
    passed = all(results.values())
    log("NOTE: the FEM grasp simulation itself (run_grasp_evaluation.py) needs NVIDIA "
        "Isaac Gym and is not run here.")
    log("RESULT: " + ("PASS" if passed else "FAIL"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
