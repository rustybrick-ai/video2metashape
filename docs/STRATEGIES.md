# Camera-alignment strategies being compared for RGB-only mall walk-through video

Goal: camera poses + tie points from a phone video, imported into Agisoft Metashape as
already-aligned cameras (Metashape's own Align Photos fails on these videos).
Test data: ADVIO mall walks (iPhone, ground-truth paths), https://github.com/AaltoVision/ADVIO

## Current best (ADVIO 09 mall walk, 87 m, path error after scale alignment)
1. Hybrid: DROID-SLAM poses + our tie points + COLMAP bundle adjustment: 1.49 m
2. DROID-SLAM alone: 1.65 m
3. COLMAP video pipeline (ALIKED + LightGlue): 2.61 m
(ARKit on the phone, camera + IMU, for reference: 2.97 m)

## 1. Classical structure-from-motion (photogrammetry)
- COLMAP: https://github.com/colmap/colmap
- GLOMAP (global SfM): https://github.com/colmap/glomap
- hloc (feature extraction, matching and retrieval toolbox): https://github.com/cvg/Hierarchical-Localization

## 2. Learned features, matching and loop-closure retrieval
- LightGlue (matcher): https://github.com/cvg/LightGlue
- ALIKED (features): https://github.com/Shiaoming/ALIKED
- DISK (features): https://github.com/cvlab-epfl/disk
- SuperPoint (features): https://github.com/magicleap/SuperPointPretrainedNetwork
- MegaLoc (image retrieval for loop closure): https://github.com/gmberton/MegaLoc
- SALAD (image retrieval): https://github.com/serizba/salad

## 3. Dense / learned SLAM from video (pose front-ends)
- DROID-SLAM: https://github.com/princeton-vl/DROID-SLAM
- DPVO / DPV-SLAM: https://github.com/princeton-vl/DPVO
- MASt3R-SLAM: https://github.com/rmurai0610/MASt3R-SLAM
- MegaSaM: https://github.com/mega-sam/mega-sam
- FoundationSLAM (DROID + stereo foundation priors), paper only, NO PUBLIC CODE OR WEIGHTS (cannot be compared): https://arxiv.org/abs/2512.25008

## 4. Feed-forward / foundation-model reconstruction for long video
- LingBot-Map 2.0: https://github.com/Robbyant/lingbot-map-v2 (v1: https://github.com/Robbyant/lingbot-map)
- VGGT: https://github.com/facebookresearch/vggt
- VGGT-Long: https://github.com/DengKaiCQ/VGGT-Long
- SwiftVGGT: https://github.com/Jho-Yonsei/SwiftVGGT
- VGGT-SLAM 2.0: https://github.com/MIT-SPARK/VGGT-SLAM
- Pi3: https://github.com/yyfz/Pi3, and Pi-Long (chunked, long video): https://github.com/DengKaiCQ/Pi-Long
- MapAnything: https://github.com/facebookresearch/map-anything
- Depth Anything 3 (incl. streaming): https://github.com/ByteDance-Seed/Depth-Anything-3
- CUT3R: https://github.com/CUT3R/CUT3R
- TTT3R: https://github.com/Inception3D/TTT3R
- ACE0 (ACE Zero): https://github.com/nianticlabs/acezero

## 5. Methods tried earlier that need IMU or depth (reference only)
- ORB-SLAM3: https://github.com/UZ-SLAMLab/ORB_SLAM3
- OpenVINS: https://github.com/rpng/open_vins
- VINS-Fusion: https://github.com/HKUST-Aerial-Robotics/VINS-Fusion
- Basalt: https://gitlab.com/VladyslavUsenko/basalt
- OKVIS2-X: https://github.com/ethz-mrl/OKVIS2-X
- MASt3R-Fusion: https://github.com/GREAT-WHU/MASt3R-Fusion
- RTAB-Map: https://github.com/introlab/rtabmap

## Benchmarks referenced
- ORBIT++ (in-the-wild SfM benchmark): https://arxiv.org/abs/2608.22039
- ScaleMaster (large indoor scale failures): https://arxiv.org/abs/2602.18174
- VSLAM-LAB (independent SLAM comparison): https://arxiv.org/abs/2504.04457

## Added to the comparison (second batch)
- GO-SLAM (DROID-style + loop closure + full BA)
- GLORIE-SLAM
- Hi-SLAM2
- LDSO (direct sparse odometry with loop closure)
- AirSLAM (point + line features; fallback PL-SLAM / Structure-PLP-SLAM)
- VGGSfM (learned SfM with tracks)
- MASt3R-SfM
- InstantSfM (GPU SfM)

## Pipeline components being tested inside video2metashape
- GeoCalib (self-calibration + gravity from images)
- Monocular depth priors in bundle adjustment: MoGe-2, UniDepth, Depth Pro, Metric3D v2
- Manhattan / vertical-wall constraints for corridors
- Matchers: XFeat, RoMa, Efficient LoFTR, DeDoDe (with LightGlue where applicable)
- COLMAP global mapper
