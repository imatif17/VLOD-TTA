import numpy as np
from imagecorruptions import corrupt, get_corruption_names
from mmyolo.registry import TRANSFORMS

@TRANSFORMS.register_module()
class ImageCorruption:
    """Apply the same corruption to every image."""

    def __init__(self, corruption_name: str, severity: int = 1):
        all_names = get_corruption_names()
        if corruption_name not in all_names:
            raise ValueError(
                f"{corruption_name!r} is not a valid corruption; choose from {all_names}"
            )
        if not (1 <= severity <= 5):
            raise ValueError("severity must be in [1, 5]")
        self.corruption_name = corruption_name
        self.severity = severity

    def __call__(self, results):
        img = results["img"]
        # only apply on uint8 HWC images
        if isinstance(img, np.ndarray) and img.dtype == np.uint8:
            results["img"] = corrupt(
                img,
                corruption_name=self.corruption_name,
                severity=self.severity,
            )
        return results

    def __repr__(self):
        return (
            f"{self.__class__.__name__}"
            f"(corruption_name={self.corruption_name!r}, "
            f"severity={self.severity})"
        )
