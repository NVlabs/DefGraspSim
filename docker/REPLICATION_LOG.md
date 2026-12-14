---
venue: RAL
year: 2022
repo: NVlabs__DefGraspSim
url: https://github.com/NVlabs/DefGraspSim
commit: e6c1a97
paper: "DefGraspSim: Physics-Based Simulation of Grasp Outcomes for 3D Deformable Objects"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/demo/run_demo.sh, docker/demo/run_demo.py, docker/stubs/isaacgym/{__init__.py,gymapi.py}
base_image: ubuntu:22.04 (two stages; fTetWild built in the first)
gpu_required: yes (Isaac Gym, not run); demo is CPU only
data: "synthetic (rectangular prism regenerated; repo assets in drive_files are behind a Google sign-in); Panda collision meshes from franka_ros 0.8.0 (12 KB)"
demo: "Isaac-Gym-free input pipeline of examples/example.md: box STL -> fTetWild -> mesh_to_tet.py -> .tet; antipodal Panda grasp sampling -> rectangle_grasps.h5; repo metric code vs analytic values; panda_fk unit tests"
run_command: docker build --progress=plain -t osrr/nvlabs__defgraspsim:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/nvlabs__defgraspsim:demo
result: partial
result_detail: "panda_fk tests 5 passed; .tet 382 nodes/1524 tets, volume error 3e-8; 204 antipodal candidates -> 80 collision-free grasps in h5; deformation/strain-energy metrics match analytic values; RESULT: PASS. FEM grasp simulation (pickup/reorient/shake/twist) not run: Isaac Gym needs NVIDIA login"
fixes: fTetWild needs CMake >= 3.20 (Ubuntu 22.04 builder); copy fTetWild's own libtbb.so.12 into runtime image; numpy<1.24 for np.bool in graspsampling; Panda hand.stl/finger.stl fetched from franka_ros since repo links are dangling; isaacgym gymapi math-type stub for panda_fk tests and get_franka_rpy
image_size: 589 MB
build_minutes: 8
work_minutes: 45
date: "2026-12-14"
---

## Summary

DefGraspSim evaluates Franka Panda grasps on FEM deformable objects with four tests (pickup, reorient,
shake, twist) in NVIDIA Isaac Gym Preview. Two things block the core method: Isaac Gym can only be
downloaded after an NVIDIA developer login (not done, per the rules), and all binary assets (the example
`rectangle.tet`/`rectangle_grasps.h5`, the platform meshes, the Panda meshes of `franka_description` and
`graspsampling`) are symlinks into `drive_files/`, whose Google Drive zip (both v1.0 and v1.1 IDs) now returns a
Google sign-in page (HTTP 401). The replication therefore runs everything that does not need the simulator:
the mesh-preparation and grasp-generation pipeline of `examples/example.md` on a regenerated rectangular prism,
the repository's Isaac-Gym-free metric code checked against analytic values, and the `panda_fk` unit tests.
All of it passes. Result: **partial** (the paper's simulation results are not reproduced).

## Repository

- `run_grasp_evaluation.py` + `grasp_evaluator/` + `utils/pandafsm.py`: Isaac Gym simulation (needs `isaacgym`).
- `utils/panda_fk.py`, `utils/tet_based_metrics.py`, `utils/metrics_features_utils.py`: math/metrics (the last
  imports `gymapi` only for `Quat`).
- `mesh_to_tet.py`: fTetWild `.mesh` -> Isaac Gym `.tet`.
- `graspsampling-py-defgraspsim/`: NVIDIA grasp sampler (antipodal sampler used for the paper's candidates).
- `tests/utils/`: pytest tests (both import `isaacgym.gymapi`).
- 51 dangling symlinks into `drive_files/` (all meshes, images, h5 files).

## Steps

1. Read README, `examples/example.md`, sources. Triage: Python, no NN training, Isaac Gym required for the core.
2. `get_drive_files.sh`: `drive.usercontent.google.com/download?id=1WqELmrv...` and the v1.0 ID return
   `<title>Google Drive: Sign-in`; `drive.google.com/file/d/<id>/view` -> HTTP 401. Data unavailable.
3. Isaac Gym: only via developer.nvidia.com after login; not attempted. Not present on the host.
4. Dockerfile (first try, ubuntu:20.04): fTetWild at commit 8118f81 fails:
   `CMake 3.20 or higher is required. You are running version 3.16.3` -> both stages on ubuntu:22.04
   (Python 3.10, numpy 1.21.6, scipy 1.7.3, trimesh 3.9.43, rtree 1.0.1, python-fcl 0.7.0.5, h5py 3.7.0).
   Built with `cmake --build -j3`, `MAKEFLAGS=-j3`; all runs with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`.
5. First run: `FloatTetwild_bin: error while loading shared libraries: libtbb.so.12` -> copy the oneTBB that
   fTetWild builds into `/usr/local/lib` and check `ldd` at build time.
6. Panda meshes: `hand.stl`/`finger.stl` taken from `frankaemika/franka_ros` tag 0.8.0 (collision meshes) and
   passed to `graspsampling.hands.PandaGripper` by absolute path.
7. `docker/stubs/isaacgym/gymapi.py`: pure-Python `Vec3`/`Quat` (Hamilton product)/`Transform` so that
   `tests/utils/panda_fk_test.py` and `get_franka_rpy` import. `tests/utils/metrics_features_utils_test.py`
   is stale (tests `get_desired_rpy`, which no longer exists) and is not run.
8. Second run: metric check of a 10% squeeze failed my exact tolerance (5.186e-3 vs 5.121e-3): the metric
   removes a best-fit Kabsch rigid motion, which absorbs part of an anisotropic squeeze on a non-symmetric node
   cloud. Tolerance set to 5% (rigid-motion and strain-energy checks stay tight).
9. Third run: all PASS. Also tested as host user with `-e DEMO_OUT=/out -v ...`: files written.
   Image runs as non-root `USER demo`.

## Result

```
[demo] === unit tests: tests/utils/panda_fk_test.py ===
5 passed in 0.15s
[demo] running: /usr/local/bin/FloatTetwild_bin -i .../rectangle.stl -o .../rectangle.mesh --max-threads 3 -l 0.1 --level 0
# Vertices, # Tetrahedra: 382 1524
[demo] .tet: 382 nodes, 1524 tets, volume 1.2000e-04 m^3 (box 1.2000e-04, rel. err 2.98e-08), min |tet vol| 9.57e-09
[demo] antipodal sampler: 204 candidates, 80 collision-free, 204 non-empty closing region, 80 kept
[demo] wrote .../rectangle_grasps.h5: poses (80, 7) [px py pz w x y z], |q| in [1.000000, 1.000000]
[demo] get_franka_rpy for first grasps (ZYX, rad): [-3.142 -0.524 -3.142]; [3.142 0.524 3.142]; [0.    0.    1.571]; ...
[demo] rigid motion: mean/max deformation 2.83e-16 / 3.23e-16 m (expected 0)
[demo] 10% x-squeeze + rigid motion: max deformation 5.1939e-03 m (expected ~5.1319e-03)
[demo] strain energy (sigma_xx=1000 Pa, E=2e+05 Pa): 3.000000e-04 J (analytic 3.000000e-04 J)
[demo] check mesh     PASS
[demo] check grasps   PASS
[demo] check metrics  PASS
[demo] NOTE: the FEM grasp simulation itself (run_grasp_evaluation.py) needs NVIDIA Isaac Gym and is not run here.
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/NVlabs__DefGraspSim.git
cd NVlabs__DefGraspSim
docker build --progress=plain -t osrr/nvlabs__defgraspsim:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/nvlabs__defgraspsim:demo
# keep the generated .stl/.mesh/.tet/_grasps.h5:
mkdir -p out && docker run --rm -e DEMO_OUT=/out -v "$PWD/out:/out" --user "$(id -u):$(id -g)" \
  osrr/nvlabs__defgraspsim:demo
```

With Isaac Gym Preview (from NVIDIA, login required) and the generated files copied to
`examples/rectangle/`, the upstream command would be
`python3 run_grasp_evaluation.py --object=rectangle --grasp_ind=3 --youngs=2e5 --density=1000 --mode=pickup --write`
(not tested here).

## Limitations / notes

- The paper's contribution (FEM grasp-outcome simulation and its metrics in Isaac Gym) is not run; no numbers
  from the paper are reproduced. The `isaacgym` stub contains only math value types, not a simulator.
- The example object is regenerated (10 x 4 x 3 cm box), not the authors' `rectangle.stl`, and the Panda
  meshes come from franka_ros rather than the authors' (missing) copies; the grasp set therefore differs.
- Upstream issues worth reporting: `get_drive_files.sh` Drive links require sign-in; stale test
  `metrics_features_utils_test.py::test_get_desired_rpy`; `np.bool` in `graspsampling/collision.py`.
- No GPU used. No containers left running; image `osrr/nvlabs__defgraspsim:demo` (589 MB) kept.
