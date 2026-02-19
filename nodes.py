import requests
from io import BytesIO
from PIL import Image, ImageOps
import torch
import numpy as np
import av
from comfy.comfy_types.node_typing import IO

# 🧩 LastFrameFromFrames
class LastFrameFromFrames:
    """
    Returns the last frame from an IMAGE batch.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("LAST_FRAME",)
    FUNCTION = "get_last_frame"
    CATEGORY = "Remhes/Remote"
    OUTPUT_NODE = True

    def get_last_frame(self, frames):
        if frames is None:
            raise ValueError("No frames input provided.")

        if isinstance(frames, torch.Tensor):
            if frames.ndim == 4:
                if frames.shape[0] == 0:
                    raise ValueError("Frames input is empty.")
                return (frames[-1:].contiguous(),)
            if frames.ndim == 3:
                return (frames.unsqueeze(0).contiguous(),)

        raise ValueError("Invalid frames input. Expected IMAGE tensor with shape (N,H,W,C) or (H,W,C).")


# 🧩 FixFrames
class FixFrames:
    """
    Ensures an IMAGE batch has exactly fix_frames frames.
    If input has more frames, drops frames from the end.
    If input has fewer frames, clones the last frame.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "fix_frames": ("INT", {"default": 1, "min": 1, "max": 100000, "step": 1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("FRAMES",)
    FUNCTION = "fix_frames_count"
    CATEGORY = "Remhes/Remote"
    OUTPUT_NODE = True

    def fix_frames_count(self, frames, fix_frames):
        if frames is None:
            raise ValueError("No frames input provided.")

        if not isinstance(frames, torch.Tensor):
            raise ValueError("Invalid frames input. Expected IMAGE tensor.")

        if frames.ndim == 3:
            frames = frames.unsqueeze(0)
        elif frames.ndim != 4:
            raise ValueError("Invalid frames input. Expected IMAGE tensor with shape (N,H,W,C) or (H,W,C).")

        current_count = int(frames.shape[0])
        target_count = int(fix_frames)

        if current_count == 0:
            raise ValueError("Frames input is empty.")

        if current_count > target_count:
            return (frames[:target_count].contiguous(),)

        if current_count < target_count:
            pad_count = target_count - current_count
            last_frame = frames[-1:].clone().contiguous()
            padded = torch.cat([frames, last_frame.repeat(pad_count, 1, 1, 1)], dim=0)
            return (padded.contiguous(),)

        return (frames.contiguous(),)


# 🧩 PassThroughAny
class PassThroughAny:
    """
    Generic passthrough node for API workflows.
    Returns input unchanged so you can keep graph structure while skipping logic.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": (IO.ANY,),
            },
        }

    RETURN_TYPES = (IO.ANY,)
    RETURN_NAMES = ("VALUE",)
    FUNCTION = "passthrough"
    CATEGORY = "Remhes/Remote"
    OUTPUT_NODE = True

    def passthrough(self, value):
        return (value,)


# 🧩 PassThrough10
class PassThrough10:
    """
    Generic 10-in/10-out passthrough node for API workflows.
    Useful when skipping nodes with multiple used outputs while preserving indices.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "in_1": (IO.ANY,),
                "in_2": (IO.ANY,),
                "in_3": (IO.ANY,),
                "in_4": (IO.ANY,),
                "in_5": (IO.ANY,),
                "in_6": (IO.ANY,),
                "in_7": (IO.ANY,),
                "in_8": (IO.ANY,),
                "in_9": (IO.ANY,),
                "in_10": (IO.ANY,),
            },
        }

    RETURN_TYPES = (IO.ANY, IO.ANY, IO.ANY, IO.ANY, IO.ANY, IO.ANY, IO.ANY, IO.ANY, IO.ANY, IO.ANY)
    RETURN_NAMES = ("OUT_1", "OUT_2", "OUT_3", "OUT_4", "OUT_5", "OUT_6", "OUT_7", "OUT_8", "OUT_9", "OUT_10")
    FUNCTION = "passthrough10"
    CATEGORY = "Remhes/Remote"
    OUTPUT_NODE = True

    def passthrough10(self, in_1, in_2, in_3, in_4, in_5, in_6, in_7, in_8, in_9, in_10):
        return (in_1, in_2, in_3, in_4, in_5, in_6, in_7, in_8, in_9, in_10)


# --- Register nodes with ComfyUI ---
NODE_CLASS_MAPPINGS = {
    "LastFrameFromFrames": LastFrameFromFrames,
    "FixFrames": FixFrames,
    "PassThroughAny": PassThroughAny,
    "PassThrough10": PassThrough10,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LastFrameFromFrames": "🧩 Last Frame from Frames",
    "FixFrames": "🧩 Fix Frames",
    "PassThroughAny": "🧩 PassThrough Any",
    "PassThrough10": "🧩 PassThrough 10",
}
