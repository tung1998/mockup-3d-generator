"""Local vision models: SAM 2 cuts the garment mask, Depth Anything V2 measures its shape. Both run on the CPU, free.

The language model only says *where* (a coarse outline, a few points); it cannot place an edge to the pixel
(36 points ~140px apart, each off by 15-30px), and the pixel heuristics that tried to snap it to the fabric
(masks.snap_outline / grow_into_garment) bled into skin and left jagged edges. SAM 2 takes those points as a
prompt and returns the edge itself. Depth Anything gives the body/fold shape the warp grid follows, instead
of guessing it from shading.

Optional: needs `pip install -e .[vision]` (torch, torchvision, transformers); weights download once from
Hugging Face (~280 MB). Without them, or with MOCKGEN_VISION=off (the tests), get() returns None and the
steps fall back to the pixel heuristics."""
import os
import threading

import numpy as np
from PIL import Image

SAM_MODEL = "facebook/sam2.1-hiera-small"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"

_lock = threading.Lock()
_instance = None
_failed = False


class Vision:
    def __init__(self, sam_model: str = SAM_MODEL, depth_model: str = DEPTH_MODEL):
        self.sam_model, self.depth_model = sam_model, depth_model
        self._sam = self._depth = None
        self._run = threading.Lock()  # the web server runs jobs in threads; the models are not re-entrant

    def _load_sam(self):
        if self._sam is None:
            from transformers import Sam2Model, Sam2Processor
            self._sam = Sam2Processor.from_pretrained(self.sam_model), Sam2Model.from_pretrained(self.sam_model).eval()
        return self._sam

    def _load_depth(self):
        if self._depth is None:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            self._depth = (AutoImageProcessor.from_pretrained(self.depth_model),
                           AutoModelForDepthEstimation.from_pretrained(self.depth_model).eval())
        return self._depth

    def segment(self, image: Image.Image, box, points, labels) -> np.ndarray:
        """Mask logits (H×W float32, > 0 = inside) for the object in `box` (x0, y0, x1, y1 px), with
        `points` [[x, y], ...] px labelled 1 (on it) or 0 (not on it)."""
        import torch
        with self._run:
            processor, model = self._load_sam()
            kwargs = {"input_boxes": [[[float(v) for v in box]]]}
            if len(points):
                kwargs.update(input_points=[[[[float(x), float(y)] for x, y in points]]],
                              input_labels=[[[int(v) for v in labels]]])
            inputs = processor(images=image.convert("RGB"), return_tensors="pt", **kwargs)
            with torch.no_grad():
                out = model(**inputs, multimask_output=False)
            logits = processor.post_process_masks(out.pred_masks, inputs["original_sizes"], binarize=False)[0]
        return logits[0, 0].numpy().astype(np.float32)

    def depth(self, image: Image.Image) -> np.ndarray:
        """Relative inverse depth (H×W float32, larger = nearer; scale and shift unknown)."""
        import torch
        with self._run:
            processor, model = self._load_depth()
            inputs = processor(images=image.convert("RGB"), return_tensors="pt")
            with torch.no_grad():
                d = model(**inputs).predicted_depth
            d = torch.nn.functional.interpolate(d[:, None], size=image.size[::-1], mode="bicubic")
        return d[0, 0].numpy().astype(np.float32)


def get() -> Vision | None:
    """The shared models, or None when they are off or not installed."""
    global _instance, _failed
    if os.environ.get("MOCKGEN_VISION", "").lower() in ("0", "off", "false", "no") or _failed:
        return None
    with _lock:
        if _instance is None:
            try:
                import torch  # noqa: F401
                import torchvision  # noqa: F401
                import transformers  # noqa: F401
            except ImportError:
                _failed = True
                return None
            _instance = Vision()
    return _instance
