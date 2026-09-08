from torch_radon import FanBeam


class RadonFanbeam(FanBeam):
    """Compatibility wrapper for the old torch_radon.RadonFanbeam API."""

    def __init__(
        self,
        resolution=None,
        angles=None,
        source_distance=None,
        det_distance=None,
        det_count=None,
        det_spacing=None,
        clip_to_circle=False,
        **kwargs,
    ):
        if angles is None:
            angles = kwargs.pop("angles", None)
        if det_count is None:
            det_count = kwargs.pop("det_count", resolution)
        if source_distance is None:
            source_distance = kwargs.pop("src_dist", None)
        if det_distance is None:
            det_distance = kwargs.pop("det_dist", None)

        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unsupported RadonFanbeam arguments: {unknown}")
        if angles is None:
            raise TypeError("RadonFanbeam requires angles")
        if det_count is None:
            raise TypeError("RadonFanbeam requires det_count")

        super().__init__(
            det_count=int(det_count),
            angles=angles,
            src_dist=source_distance,
            det_dist=det_distance,
            det_spacing=det_spacing,
        )

        self.resolution = resolution
        self.clip_to_circle = clip_to_circle
