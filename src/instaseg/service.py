from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Protocol

import grpc
import numpy as np

from .generated import instance_segmentation_pb2 as pb2
from .generated import instance_segmentation_pb2_grpc as pb2_grpc

LOGGER = logging.getLogger(__name__)


class Segmenter(Protocol):
    def segment(self, image: np.ndarray, x: int, y: int) -> np.ndarray: ...

    def segment_box(
        self, image: np.ndarray, box: tuple[float, float, float, float]
    ) -> np.ndarray: ...


class InstanceSegmentationService(pb2_grpc.InstanceSegmentationServicer):
    def __init__(self, segmenter: Segmenter, max_image_pixels: int) -> None:
        self._segmenter = segmenter
        self._max_image_pixels = max_image_pixels

    def Segment(
        self, request: pb2.SegmentRequest, context: grpc.ServicerContext
    ) -> pb2.SegmentResponse:
        image = self._decode_image(request, context)
        height, width = image.shape[:2]
        x, y = request.x, request.y
        if x >= width or y >= height:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"point ({x}, {y}) is outside {width}x{height} image",
            )
        return self._predict(image, context, lambda: self._segmenter.segment(image, x, y))

    def SegmentBox(
        self, request: pb2.SegmentBoxRequest, context: grpc.ServicerContext
    ) -> pb2.SegmentResponse:
        image = self._decode_image(request, context)
        height, width = image.shape[:2]
        x, y = request.box_x, request.box_y
        if request.box_width == 0 or request.box_height == 0:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, "box_width and box_height must be positive"
            )
        right, bottom = x + request.box_width, y + request.box_height
        if right > width or bottom > height:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"box ({x}, {y}, {right}, {bottom}) is outside {width}x{height} image",
            )
        box = (x, y, right, bottom)
        return self._predict(image, context, lambda: self._segmenter.segment_box(image, box))

    def _decode_image(
        self, request: pb2.SegmentRequest | pb2.SegmentBoxRequest, context: grpc.ServicerContext
    ) -> np.ndarray:
        width, height = request.width, request.height
        if width == 0 or height == 0:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "width and height must be non-zero")
        pixels = width * height
        if pixels > self._max_image_pixels:
            context.abort(
                grpc.StatusCode.RESOURCE_EXHAUSTED,
                f"image has {pixels} pixels; limit is {self._max_image_pixels}",
            )
        expected_bytes = pixels * 3
        if len(request.rgb8) != expected_bytes:
            context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                f"rgb8 has {len(request.rgb8)} bytes; expected {expected_bytes}",
            )
        return np.frombuffer(request.rgb8, dtype=np.uint8).reshape(height, width, 3)

    def _predict(
        self,
        image: np.ndarray,
        context: grpc.ServicerContext,
        predict: Callable[[], np.ndarray],
    ) -> pb2.SegmentResponse:
        try:
            mask = np.asarray(predict(), dtype=np.bool_)
        except Exception as exc:
            LOGGER.exception("SAM 2 inference failed")
            context.abort(grpc.StatusCode.INTERNAL, f"segmentation failed: {exc}")

        if mask.shape != image.shape[:2]:
            LOGGER.error("Invalid model mask shape: %s", mask.shape)
            context.abort(grpc.StatusCode.INTERNAL, "model returned an invalid mask shape")
        return pb2.SegmentResponse(mask=np.ascontiguousarray(mask, dtype=np.uint8).tobytes())
