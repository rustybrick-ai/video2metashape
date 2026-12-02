"""video2metashape: video (MP4/MOV) -> SfM project folder for Agisoft Metashape."""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HELP = """\
Pipeline: frame selection at a target overlap (video_frames.py: ORB + homography,
sharpest frame near the threshold, rotation tag applied, full resolution)
-> hloc local features + LightGlue matching on sequential pairs (k nearest
frames in time) + MegaLoc retrieval pairs (loop closure) -> pycolmap
reconstruction with one shared camera (RADIAL: f, cx, cy, k1, k2; refined by
bundle adjustment) -> <out>/ with images/, Bundler (bundle.out + list.txt),
Agisoft XML, COLMAP text, sparse PLY, import_to_metashape.py and README.txt.

Features:
  aliked      ALIKED-n16 (BSD-3-Clause) + LightGlue (Apache-2.0). Default;
              weights usable commercially.
  superpoint  SuperPoint + LightGlue. The SuperPoint weights (Magic Leap) are
              licensed for NON-COMMERCIAL research use only.
Retrieval: MegaLoc (MIT; DINOv2 backbone, Apache-2.0).
The reconstruction has arbitrary scale (video only, no LiDAR/ARKit).
"""

log = logging.getLogger("v2m")


def parse():
    ap = argparse.ArgumentParser(prog="video2metashape", description=HELP,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="input video (.mp4 / .mov)")
    ap.add_argument("--out", type=Path, help="output folder (default: ./<video_stem>_metashape)")
    ap.add_argument("--overlap", type=float, default=0.80,
                    help="target overlap between consecutive selected frames, 0-1 (default 0.8)")
    ap.add_argument("--scene", choices=["auto", "walkthrough", "object"], default="auto",
                    help="walkthrough: walking forward through a space (symmetric overlap, denser "
                         "frames, long sequential window, loop pairs only beyond a time gap); "
                         "object: orbiting/scanning an object. auto = walkthrough for videos "
                         "longer than 30 s (default)")
    ap.add_argument("--max-gap-s", type=float, default=None,
                    help="save a frame at least this often (default 2.0 object / 1.0 walkthrough, 0=off)")
    ap.add_argument("--min-gap-s", type=float, default=None,
                    help="never save frames closer than this (default 0 object / 0.1 walkthrough)")
    ap.add_argument("--features", choices=["aliked", "superpoint"], default="aliked",
                    help="aliked (default, commercial-friendly) | superpoint (NON-COMMERCIAL weights)")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto = CUDA if available (default); cpu is for debugging (slow)")
    ap.add_argument("--seq-k", type=int, default=None,
                    help="sequential pairs: k next frames in time (default 10 object / 15 walkthrough)")
    ap.add_argument("--loop-gap", type=int, default=None,
                    help="retrieval pairs only between frames more than this many frames apart "
                         "(default = seq-k object / 3*seq-k walkthrough)")
    ap.add_argument("--retrieval-k", type=int, default=None,
                    help="loop pairs: MegaLoc top-k per frame beyond --loop-gap (default 20 object / 10 walkthrough, 0=off)")
    ap.add_argument("--camera-model", choices=["RADIAL", "SIMPLE_RADIAL"], default="RADIAL",
                    help="shared camera model (both are exact in Bundler; default RADIAL = f, k1, k2)")
    ap.add_argument("--mapper", choices=["incremental", "global"], default="incremental",
                    help="pycolmap incremental mapper (default) or global mapper (GLOMAP in COLMAP 4)")
    ap.add_argument("--loop-min-inliers", type=int, default=0,
                    help="drop verified loop pairs with fewer inliers (0 = COLMAP default)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="use only the first N selected frames (e.g. fast self-calibration); 0 = all")
    ap.add_argument("--max-keypoints", type=int, default=4096, help="keypoints per image (default 4096)")
    ap.add_argument("--stop-after-matching", action="store_true",
                    help="stop after features + matching (GPU part); re-run to map from the cache")
    ap.add_argument("--mask-people", action="store_true",
                    help="drop keypoints on people (torchvision Mask R-CNN) before matching")
    ap.add_argument("--frame-step", type=float, default=0.0,
                    help="fixed time step between frames in s (instead of overlap-based selection)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default: all CPUs allowed to this process)")
    return ap.parse_args()


def setup_device(device: str, threads: int):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(threads)
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # hloc picks cuda whenever it is available
    import torch
    torch.set_num_threads(threads)
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda but CUDA is not available (docker: run with --gpus all)")
    use_cuda = device != "cpu" and torch.cuda.is_available()
    if not use_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    return "cuda:" + torch.cuda.get_device_name(0) if use_cuda else "cpu"


def frames_script() -> Path:
    return Path(__file__).resolve().parent / "video_frames.py"


def video_duration(video: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                        "default=nw=1:nk=1", str(video)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def apply_scene_defaults(a):
    if a.scene == "auto":
        a.scene = "walkthrough" if video_duration(a.input) > 30 else "object"
    walk = a.scene == "walkthrough"
    defaults = dict(max_gap_s=1.0 if walk else 2.0, min_gap_s=0.1 if walk else 0.0,
                    seq_k=15 if walk else 10, retrieval_k=10 if walk else 20)
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.loop_gap is None:
        a.loop_gap = 3 * a.seq_k if walk else a.seq_k
    a.overlap_mode = "symmetric" if walk else "oneway"


def select_frames(video: Path, out: Path, overlap: float, max_gap: float, min_gap: float,
                  mode: str, max_frames: int = 0) -> list[str]:
    img_dir, csv_path = out / "images", out / "frames.csv"
    if csv_path.exists() and img_dir.is_dir():
        log.info("frames: reusing %s (delete it to re-select)", csv_path)
    else:
        cmd = [sys.executable, str(frames_script()), str(video), "--out-dir", str(img_dir),
               "--overlap", str(overlap), "--max-gap-s", str(max_gap), "--min-gap-s", str(min_gap),
               "--overlap-mode", mode, "--format", "jpg", "--no-mp4", "--max-frames", str(max_frames)]
        log.info("frames: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
        shutil.move(str(img_dir / "frames.csv"), csv_path)
    with open(csv_path) as f:
        return [r["file"] for r in csv.DictReader(f)]


def main():
    a = parse()
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="[v2m %(asctime)s] %(message)s", datefmt="%H:%M:%S")
    if not a.input.exists():
        sys.exit(f"not found: {a.input}")
    if not 0 < a.overlap < 1:
        sys.exit("--overlap must be between 0 and 1")
    apply_scene_defaults(a)
    threads = a.threads or len(os.sched_getaffinity(0))
    dev = setup_device(a.device, threads)
    log.info("device: %s, threads: %d, features: %s, scene: %s (seq-k %d, loop-gap %d, "
             "retrieval-k %d, overlap-mode %s)", dev, threads, a.features, a.scene, a.seq_k,
             a.loop_gap, a.retrieval_k, a.overlap_mode)

    out = (a.out or Path.cwd() / f"{a.input.stem}_metashape").resolve()
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    timing = {}

    t = time.time()
    if a.frame_step > 0:  # fixed steps: only the time-out saves frames
        names = select_frames(a.input.resolve(), out, 0.01, a.frame_step, a.frame_step, "oneway", a.max_frames)
    else:
        names = select_frames(a.input.resolve(), out, a.overlap, a.max_gap_s, a.min_gap_s,
                              a.overlap_mode, a.max_frames)
    timing["frames_s"] = time.time() - t
    from PIL import Image
    with Image.open(out / "images" / names[0]) as im:
        res = im.size
    log.info("frames: %d selected, %dx%d", len(names), *res)

    from . import export, sfm, verify
    t = time.time()
    pairs, feats, matches, st = sfm.extract_and_match(out / "images", names, work, a.features,
                                                      a.seq_k, a.retrieval_k, a.loop_gap, a.mask_people,
                                                      a.max_keypoints)
    timing["features_matching_s"] = time.time() - t
    if a.stop_after_matching:
        print(f"stopped after matching ({timing['features_matching_s']:.0f} s)")
        return
    t = time.time()
    rec, n_models, sizes = sfm.reconstruct(out / "images", names, pairs, feats, matches,
                                           work / "sfm", a.camera_model, a.mapper, threads,
                                           dev.startswith("cuda"), a.loop_gap, a.loop_min_inliers)
    timing["mapping_s"] = time.time() - t
    if rec is None:
        sys.exit("reconstruction failed: no model (too little texture/overlap or pure rotation?)")
    rec.write(work / "sfm")  # binary model of the exported (largest) reconstruction

    t = time.time()
    data = export.collect(rec, names)
    (out / "colmap").mkdir(exist_ok=True)
    rec.write_text(out / "colmap")
    # shared writer (slam_bench/tools/export_metashape.py): files + its own read-back checks
    shared = export.em.write_folder(out, data, title=out.name)
    # independent cross-check against pycolmap's own projection
    vb = verify.check_bundler(out / "bundle.out", out / "list.txt", rec, names)
    vx = verify.check_xml(out / "cameras_agisoft.xml", rec, names)
    timing["export_verify_s"] = time.time() - t
    timing["total_s"] = time.time() - t0

    K = data["K"]
    report = dict(
        input=str(a.input), scene=a.scene, device=dev, threads=threads, features=a.features, mapper=a.mapper,
        overlap_target=a.overlap, frames_selected=len(names), resolution=list(res),
        registered_images=rec.num_reg_images(), total_images=len(names),
        mean_reprojection_error_px=rec.compute_mean_reprojection_error(),
        points3D=rec.num_points3D(), num_models=n_models, model_sizes=sizes,
        intrinsics=K, **st, verify_bundler=vb, verify_xml=vx, verify_export=shared,
        timing={k: round(v, 1) for k, v in timing.items()})
    (out / "report.json").write_text(json.dumps(report, indent=1))
    summary = summary_text(report)
    notes = ("\nALSO HERE (video2metashape)\n  frames.csv  frame file -> video frame, time, overlap\n"
             "  colmap/     COLMAP text model\n  report.json run statistics and checks\n"
             "  work/       hloc features/matches, COLMAP database + binary model\n")
    export.em.write_folder(out, data, title=f"{out.name} (video2metashape)", summary=summary, notes=notes)
    print("\n" + summary)
    print(f"\noutput: {os.environ.get('V2M_HOST_OUT') or out}")


def summary_text(r: dict) -> str:
    K = r["intrinsics"]
    s = [f"frames selected      : {r['frames_selected']} ({r['resolution'][0]}x{r['resolution'][1]}, "
         f"target overlap {r['overlap_target']:.2f})",
         f"pairs                : {r['pairs_sequential']} sequential + {r['pairs_retrieval']} retrieval",
         f"registered images    : {r['registered_images']} / {r['total_images']}",
         f"mean reproj. error   : {r['mean_reprojection_error_px']:.3f} px",
         f"3D points            : {r['points3D']}",
         f"models               : {r['num_models']} (sizes {r['model_sizes']})"
         + ("; exported the LARGEST one only" if r["num_models"] > 1 else ""),
         f"camera ({K['source']})   : f={K['fx']:.1f}px cx={K['cx']:.1f} cy={K['cy']:.1f} "
         f"k1={K['k1']:.4f} k2={K['k2']:.4f}",
         f"Bundler check        : max |bundler - colmap| projection = "
         f"{r['verify_bundler']['bundler_vs_colmap_projection_px_max']:.2e} px over "
         f"{r['verify_bundler']['observations']} observations; reproj. error from the Bundler file "
         f"{r['verify_bundler']['bundler_reproj_error_px_mean']:.3f} px",
         f"Agisoft XML check    : max |xml - colmap| projection = "
         f"{r['verify_xml']['xml_vs_colmap_projection_px_max']:.2e} px",
         f"device / runtime     : {r['device']}, {r['threads']} threads, "
         f"{r['timing']['total_s']:.0f} s total ({r['timing']})"]
    return "\n".join(s)
