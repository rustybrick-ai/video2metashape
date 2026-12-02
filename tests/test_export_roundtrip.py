"""Round-trip tests for the shared Metashape exporter (no GPU, no Metashape needed).

  python3 tests/test_export_roundtrip.py      (or: pytest tests/)

Needs numpy, pyyaml and PIL.
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from v2m import export_metashape as em  # noqa: E402


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return em.quat_to_R(*q)


def synthetic(K, n_cams=6, n_pts=300, seed=0, unregistered=(2,)):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3, 3, (n_pts, 3)) + [0, 0, 8]
    poses, names = [], []
    for i in range(n_cams):
        R = em.quat_to_R(*(np.r_[rng.normal(scale=0.05, size=3), 1.0]))
        C = rng.normal(scale=0.5, size=3)
        poses.append(None if i in unregistered else (R, -R @ C))
        names.append(f"frame_{i:05d}.jpg")
    tracks = []
    for j in range(n_pts):
        tr = []
        for i, P in enumerate(poses):
            if P is None:
                continue
            uv = em.project_opencv(K, P[0], P[1], X[j:j + 1])[0]
            if 0 <= uv[0] < K["width"] and 0 <= uv[1] < K["height"]:
                tr.append((i, j, float(uv[0]), float(uv[1])))
        tracks.append(tr)
    keep = [j for j, t in enumerate(tracks) if len(t) >= 2]
    return dict(K=K, names=names, poses=poses, xyz=X[keep], rgb=np.full((len(keep), 3), 128, np.uint8),
                tracks=[tracks[j] for j in keep])


def test_sfm_camera_exact():
    """COLMAP RADIAL camera (video2metashape): Bundler and XML are both exact."""
    K = em.make_K(720, 1280, 1070.0, 1070.0, 360.0, 640.0, 0.07, -0.11)
    data = synthetic(K)
    with tempfile.TemporaryDirectory() as d:
        r = em.write_folder(Path(d), data, title="test")
        assert r["bundler_exact"]
        assert r["xml_centre_err_max"] < 1e-9 and r["xml_angle_err_deg_max"] < 1e-6
        assert r["bundler_centre_err_max"] < 1e-9 and r["bundler_angle_err_deg_max"] < 1e-6
        assert r["xml_vs_opencv_projection_px_max"] < 1e-6
        assert r["bundler_vs_opencv_projection_px_max"] < 1e-6
        assert r["bundler_tracks_vs_opencv_projection_px_max"] < 1e-6
        assert r["bundler_tracks_reproj_error_px_mean"] < 1e-4  # synthetic tracks are exact
        txt = (Path(d) / "bundle.out").read_text().splitlines()
        assert txt[1].split()[0] == "6"
        assert txt[2 + 5 * 2] == "0 0 0"  # unregistered camera 2 written as zeros


def test_opencv_camera_xml_exact():
    """Pose-only run with fx != fy, off-centre principal point and p1/p2: XML exact, Bundler flagged."""
    K = em.make_K(720, 1280, 1077.2, 1079.3, 362.145, 636.3873, 0.0478, 0.0339, -0.00033, -0.00091)
    data = synthetic(K, unregistered=())
    with tempfile.TemporaryDirectory() as d:
        r = em.write_folder(Path(d), dict(data, xyz=np.zeros((0, 3)), tracks=[]), title="test")
        assert not r["bundler_exact"]
        assert r["xml_vs_opencv_projection_px_max"] < 1e-6
        assert r["xml_centre_err_max"] < 1e-9 and r["xml_angle_err_deg_max"] < 1e-6
        assert "APPROXIMATE" in (Path(d) / "README.txt").read_text()


def test_trajectory_cli_roundtrip():
    """TUM trajectory + seq_dir with rgb0 -> export -> XML centres/orientations vs traj.txt."""
    from PIL import Image
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        seq, run, out = d / "seq", d / "run", d / "out"
        (seq / "rgb0" / "data").mkdir(parents=True)
        run.mkdir()
        (seq / "calib.yaml").write_text(
            "camera: {model: pinhole, width: 64, height: 48, fx: 50.0, fy: 51.0, cx: 31.0, cy: 25.0,\n"
            "         distortion_model: radtan, distortion: [0.01, -0.02, 0.001, -0.002]}\n")
        rows, traj = [], []
        for i in range(10):
            t_ns = 1_000_000_000 + i * 100_000_000
            Image.new("RGB", (64, 48), (i * 20, 0, 0)).save(seq / "rgb0" / "data" / f"{t_ns}.png")
            rows.append(f"{t_ns},{t_ns}.png")
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            traj.append(f"{t_ns * 1e-9:.9f} {rng.normal():.9f} {rng.normal():.9f} {rng.normal():.9f} "
                        f"{q[1]:.12f} {q[2]:.12f} {q[3]:.12f} {q[0]:.12f}")
        (seq / "rgb0" / "data.csv").write_text("#timestamp [ns],filename\n" + "\n".join(rows) + "\n")
        (run / "traj.txt").write_text("\n".join(traj) + "\n")
        import subprocess
        subprocess.run([sys.executable, "-m", "v2m.export_metashape", str(seq), str(run), str(out),
                        "--keyframes"], check=True, capture_output=True, cwd=str(HERE.parent))
        calib, T = em.read_agisoft_xml(out / "cameras_agisoft.xml")
        assert len(T) == 10
        for line in traj:
            p = list(map(float, line.split()))
            name = f"{int(round(p[0] * 1e9))}"
            Tx = T[name]
            assert np.linalg.norm(Tx[:3, 3] - p[1:4]) < 1e-6  # < 1 micron
            assert em.rot_angle_deg(Tx[:3, :3], em.quat_to_R(*p[4:8])) < 1e-6
        assert abs(calib["f"] - 51.0) < 1e-9 and abs(calib["b1"] - (50.0 - 51.0)) < 1e-9
        assert abs(calib["cx"] - (31.0 - 32.0)) < 1e-9 and abs(calib["cy"] - (25.0 - 24.0)) < 1e-9
        assert abs(calib["p1"] - (-0.002)) < 1e-12 and abs(calib["p2"] - 0.001) < 1e-12  # swapped


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
