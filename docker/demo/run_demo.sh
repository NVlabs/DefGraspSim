#!/usr/bin/env bash
# Headless DefGraspSim demo without Isaac Gym (see docker/demo/run_demo.py).
# 1) the repository's own unit tests for utils/panda_fk.py (Isaac Gym math types
#    supplied by docker/stubs/isaacgym), 2) the mesh -> .tet -> grasp-h5 -> metrics
#    pipeline. Prints "[demo] RESULT: PASS|FAIL" and exits 0|1.
set -u
cd "${DGS_ROOT:-/opt/DefGraspSim}" || exit 1

echo "[demo] === unit tests: tests/utils/panda_fk_test.py ==="
python3 -m pytest -q -p no:cacheprovider tests/utils/panda_fk_test.py
tests_rc=$?

echo "[demo] === mesh / grasp / metric pipeline ==="
python3 docker/demo/run_demo.py
demo_rc=$?

if [ "$tests_rc" -eq 0 ] && [ "$demo_rc" -eq 0 ]; then
  echo "[demo] FINAL: unit tests PASS, pipeline PASS"
  exit 0
fi
echo "[demo] FINAL: unit tests rc=$tests_rc, pipeline rc=$demo_rc"
exit 1
