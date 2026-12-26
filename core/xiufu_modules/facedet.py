"""Cross-platform face/eyes detector entrypoint (`PatchHub v2.0` unified in-process YuNet).

Delegates directly to `_shim.builtin_face_detector_command()` which runs OpenCV 5 native
`cv2.FaceDetectorYN` (`models/face_detection_yunet_2023mar.onnx`) with graceful fallback.
No external MediaPipe virtual environment is required.
"""

from ._shim import builtin_face_detector_command

LICENSE = "OpenCV YuNet Apache-2.0 / MIT"


class FaceEnvError(Exception):
    pass


def status():
    from patch_hub.core.face_tracker import get_face_tracker

    tr = get_face_tracker()
    return {
        "可用": True,
        "backend": tr.backend,
        "yunet_model_path": str(tr.model_path) if tr.model_path else None,
        "许可": LICENSE,
        "问题": None,
    }


def setup(say=print):
    st = status()
    say(f"PatchHub v2.0 使用进程内统一检测器：{st['backend']}")
    return st


def command(mode="face"):
    """Return built-in in-process YuNet detector command (`mode`: 'face' or 'eyes')."""
    return builtin_face_detector_command(mode)
