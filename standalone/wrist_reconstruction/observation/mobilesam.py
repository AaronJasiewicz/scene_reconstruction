"""Box-prompted MobileSAM masks. Encode one RGB image, then query its entities."""
import numpy as np
from mobile_sam import SamPredictor, sam_model_registry
from wrist_reconstruction.settings import settings


def load_predictor(checkpoint, device):
    """Load the MobileSAM TinyViT weights on the chosen inference device."""
    encoder = settings().observation.sam_encoder
    if encoder not in sam_model_registry:
        raise ValueError(f"Unknown MobileSAM encoder {encoder}")
    model = sam_model_registry[encoder](checkpoint=str(checkpoint)).to(device).eval()
    return SamPredictor(model)


def segment(predictor, prompt, shape):
    """Return a boolean mask for one xyxy box and optional positive/negative xy clicks."""
    height, width = shape
    box = np.asarray(prompt["box"], dtype=float)
    if box.shape != (4,) or not (0 <= box[0] < box[2] < width and 0 <= box[1] < box[3] < height):
        raise ValueError(f"Invalid pixel box {box} for {width} × {height}")
    positive, negative = prompt.get("positive", []), prompt.get("negative", [])
    xy = np.asarray(positive + negative, dtype=float).reshape(-1, 2)
    if not np.all((xy >= 0) & (xy < [width, height])):
        raise ValueError("Prompt point outside image")
    labels = np.repeat([1, 0], [len(positive), len(negative)])
    masks, _, _ = predictor.predict(box=box, point_coords=xy if len(xy) else None,
                                    point_labels=labels if len(xy) else None, multimask_output=False)
    if not masks[0].any():
        raise ValueError(f"Empty mask for box {box}")
    return masks[0]


def segment_view(predictor, image, prompts):
    """Encode an RGB image once and return one boolean mask per named prompt."""
    if not prompts:
        return {}
    predictor.set_image(image)
    return {name: segment(predictor, prompt, image.shape[:2]) for name, prompt in prompts.items()}
