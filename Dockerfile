#### DefGraspSim (RAL 2022) -- headless demo of the Isaac-Gym-free parts.
####
#### The FEM grasp simulation (run_grasp_evaluation.py / grasp_evaluator) needs NVIDIA
#### Isaac Gym, which is only downloadable after an NVIDIA developer login, and the
#### example assets (drive_files: rectangle.tet, rectangle_grasps.h5, Panda meshes) are
#### no longer publicly downloadable from Google Drive. This image therefore runs the
#### input pipeline of examples/example.md on a regenerated rectangular prism:
####   surface mesh -> fTetWild -> mesh_to_tet.py -> .tet
####   graspsampling AntipodalSampler (Panda gripper) -> rectangle_grasps.h5 ('poses')
####   repository metric code (deformation / strain energy / Panda RPY) vs. analytic values
#### plus the repository unit tests for utils/panda_fk.py. CPU only, ~1 min.
####
#### Build (from the repository root; fTetWild is compiled with 3 parallel jobs):
####   docker build --progress=plain -t osrr/nvlabs__defgraspsim:demo .
#### Run (prints "[demo] RESULT: PASS|FAIL", exits 0|1):
####   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void --name osrr_defgraspsim \
####     osrr/nvlabs__defgraspsim:demo
#### Keep outputs (.stl/.mesh/.tet/_grasps.h5) on the host:
####   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_OUT=/out \
####     -v "$PWD/out:/out" --user "$(id -u):$(id -g)" osrr/nvlabs__defgraspsim:demo
#### Options: -e DEMO_GRASPS=400 (sampled candidates), -e DEMO_SEED=0.

FROM ubuntu:22.04 AS ftetwild
ARG FTETWILD_COMMIT=8118f810478e0e65a7bf2d8cecdc5e203a876e97
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates libgmp-dev && \
    rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/wildmeshing/fTetWild.git /src/fTetWild && \
    git -C /src/fTetWild checkout ${FTETWILD_COMMIT} && \
    cmake -S /src/fTetWild -B /src/fTetWild/build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build /src/fTetWild/build --target FloatTetwild_bin -j3 && \
    cp /src/fTetWild/build/FloatTetwild_bin /usr/local/bin/ && \
    mkdir -p /opt/ftetwild-lib && \
    find /src/fTetWild/build -name 'libtbb*.so*' -exec cp -P {} /opt/ftetwild-lib/ \;

FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 MAKEFLAGS=-j3
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip curl ca-certificates libgmp10 libgomp1 libspatialindex-c6 && \
    rm -rf /var/lib/apt/lists/*
# Versions of the paper's era (2021-22, Python 3.10); numpy < 1.24 because graspsampling uses np.bool.
RUN pip3 install --no-cache-dir \
        "numpy==1.21.6" "scipy==1.7.3" "h5py==3.7.0" "matplotlib==3.5.3" "plotly==5.10.0" \
        "trimesh==3.9.43" "rtree==1.0.1" "python-fcl==0.7.0.5" "pytest==7.1.3"
COPY --from=ftetwild /usr/local/bin/FloatTetwild_bin /usr/local/bin/FloatTetwild_bin
# fTetWild links against the oneTBB it builds itself (libtbb.so.12).
COPY --from=ftetwild /opt/ftetwild-lib/ /usr/local/lib/
RUN ldconfig && ldd /usr/local/bin/FloatTetwild_bin | grep -v "not found" > /dev/null && \
    ! ldd /usr/local/bin/FloatTetwild_bin | grep "not found"

# Panda collision meshes (the repo's copies are dangling links into drive_files);
# same files as franka_ros/franka_description (Apache-2.0), pinned to tag 0.8.0.
ARG FRANKA_ROS_TAG=0.8.0
RUN mkdir -p /opt/panda_gripper && for f in hand.stl finger.stl; do \
        curl -fsSL -o /opt/panda_gripper/$f \
        https://raw.githubusercontent.com/frankaemika/franka_ros/${FRANKA_ROS_TAG}/franka_description/meshes/collision/$f; \
    done

COPY . /opt/DefGraspSim
WORKDIR /opt/DefGraspSim
ENV DGS_ROOT=/opt/DefGraspSim \
    FTETWILD=/usr/local/bin/FloatTetwild_bin \
    PANDA_GRIPPER_DIR=/opt/panda_gripper \
    PYTHONPATH=/opt/DefGraspSim:/opt/DefGraspSim/graspsampling-py-defgraspsim:/opt/DefGraspSim/docker/stubs \
    MPLBACKEND=Agg

RUN useradd -m -u 1000 demo
USER demo
CMD ["/opt/DefGraspSim/docker/demo/run_demo.sh"]
