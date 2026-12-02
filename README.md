# video2metashape

> **Status: work in progress (pre-release).** The pipeline runs end to end, but its default
> configuration is still being chosen on a benchmark of mall walk-through videos with ground
> truth. The strategies being compared, with links, are in [docs/STRATEGIES.md](docs/STRATEGIES.md).

This tool turns a phone video (MP4/MOV) into a project folder for Agisoft Metashape. The
cameras arrive **already aligned**: poses, one shared calibration and tie points. Metashape
does not have to align anything, and **Align Photos must not be run**, because Metashape's
own alignment fails on walk-through videos.

> LICENSE: TODO (to be decided). Until then, no licence is granted. The licences of the
> components are listed below.

## Run

```
./build.sh                                   # builds the Docker image video2metashape:latest (CUDA 12.1)
./video2metashape input.mp4 [--overlap 0.8] [--features aliked|disk|superpoint] \
                  [--device auto|cuda|cpu] [--scene auto|walkthrough|object] [--out DIR]
./video2metashape --help
```

* Docker uses the GPU with `--gpus all`. `--device cpu` is for debugging only and is slow.
* Environment variables: `V2M_CPUSET` (docker `--cpuset-cpus`), `V2M_NAME` (container name),
  `V2M_GPUS` (`none` disables the GPU).
* By default the output goes to `./<video_stem>_metashape/`.

## Pipeline

1. **Frames**: `video_frames.py` saves frames at a target overlap (`--overlap`), at full
   resolution and upright. Walk-through mode (`--scene walkthrough`, chosen automatically
   for videos over 30 s) measures overlap symmetrically (forward motion), with a gap
   between frames of at least 0.1 s and at most 1 s.
2. **Features and matching** with hloc (pinned commit) and LightGlue. Pairs are sequential
   (the next k frames) plus MegaLoc retrieval loop pairs, made only between frames more than
   `--loop-gap` frames apart. There is no exhaustive matching. Options: `--mask-people`
   removes keypoints on people (torchvision Mask R-CNN), and `--loop-min-inliers N` makes
   loop verification stricter.
3. **Reconstruction**: pycolmap 4.2 incremental mapper (default) or `--mapper global`
   (GLOMAP). All frames share one RADIAL camera (f, k1, k2, principal point at the image
   centre), which is exactly the Bundler model. If mapping produces several models, the
   largest is exported and the summary says so.
4. **Export** with the shared exporter `export_metashape.py`, described below.

Bundle adjustment runs on the CPU. The `pycolmap-cuda12` wheel's Ceres has no CUDA or cuDSS
support, so the GPU only speeds up retrieval, features and matching.

## Output folder and Metashape workflow

`images/`, `bundle.out` + `list.txt` (cameras **and tie points**, Bundler v0.3),
`cameras_agisoft.xml` (cameras + exact calibration), `sparse_points.ply`, `intrinsics.json`,
`import_to_metashape.py`, `README.txt`, `export_report.json`, plus `colmap/`, `frames.csv`,
`report.json` and `work/`.

1. Metashape: **Tools > Run Script > import_to_metashape.py**. The script creates a new
   project with the photos and imports `bundle.out`, which brings the cameras and our tie
   points. It then sets the exact shared calibration and checks that every exported camera
   is aligned. It never runs Align Photos.
   In the GUI instead: Add Photos, then File > Import > Import Cameras > Bundler. Every camera
   should show a green tick (aligned) straight after the import.
2. Tie points are only missing after a plain XML import. In that case use Match Photos, then
   Tools > Tie Points > Triangulate Tie Points. Both steps leave the poses fixed.
3. Georeferencing: place GCP markers in the Reference pane and click Update Transform. You
   can then run Optimize Cameras with tight marker accuracy.
4. Build Depth Maps, Point Cloud or Mesh as usual.

Video-only reconstructions have **arbitrary scale and frame**. The GCPs set them.

`import_to_metashape.py` was written against the Metashape 2.x Python API but **has not been
run in Metashape**.

## Shared exporter (`export_metashape.py`)

The same exporter handles any SLAM/SfM result: either a COLMAP text model, or a TUM
trajectory (T_world_cam, OpenCV camera axes) with an optional `map.ply` and an optional
`intrinsics.csv`.

```
python3 export_metashape.py <seq_dir> <run_dir> <out_dir> [--every N | --keyframes | --min-dt 0.4] \
        [--video frames.mov] [--tiepoints]
```

* For pose-only runs, `--tiepoints` triangulates tie points in this Docker image with the
  poses **fixed**: ALIKED + LightGlue features, then `pycolmap.triangulate_points`. With
  them, `bundle.out` carries tracks as well.
* Verification: after writing, the exporter reads every file back. Camera centres and
  orientations from the XML and Bundler files are compared with the input, and both are
  reprojected and compared with the OpenCV/COLMAP camera model. For the video2metashape runs
  it also compares against pycolmap's own projection (`v2m/verify.py`).
* Conventions: Bundler R_b = diag(1,-1,-1) R, t_b = diag(1,-1,-1) t, with y up and the
  origin at the centre. Metashape uses f = fy and b1 = fx - fy, cx/cy as offsets from the
  centre, and P1 = OpenCV p2, P2 = OpenCV p1.

Tests: `python3 tests/test_export_roundtrip.py` (runs on the CPU and needs no Metashape).

## Tools

* `tools/remap.py OUT DEST --mapper global|incremental`: runs the mapping again on the
  cached matches.
* `tools/to_tum.py OUT STAMPS.csv traj.txt`: writes the camera centres as a TUM trajectory for
  evaluation.
* `python -m v2m.tiepoints EXPORT_DIR [--refine]` (in the image): triangulates tie points for
  fixed poses. `--refine` then runs bundle adjustment from those poses (hybrid
  initialisation).

## Results

TODO: dev/test split over the ADVIO mall walks (dev 01, 03, 05, 07, 09; test 02, 04, 06, 08,
10), plus the office and metro walks (11-19) and degraded copies of the videos.
ADVIO: Cortés et al., "ADVIO: An Authentic Dataset for Visual-Inertial Odometry", ECCV 2018
(CC BY-NC; the data is not redistributed here).

## Licences of the components

| component | licence | default |
|---|---|---|
| hloc, LightGlue | Apache-2.0 | yes |
| ALIKED | BSD-3-Clause | yes (default features) |
| DISK | Apache-2.0 | option |
| SuperPoint weights (Magic Leap) | **non-commercial research only** | option, flagged |
| MegaLoc (retrieval), DINOv2 backbone | MIT, Apache-2.0 | yes |
| COLMAP / pycolmap (incl. GLOMAP) | BSD-3-Clause | yes |
| torchvision Mask R-CNN (people masking) | BSD-3-Clause code, COCO-trained weights | option |

The models are downloaded at build time. No weights or data are stored in this repository.
