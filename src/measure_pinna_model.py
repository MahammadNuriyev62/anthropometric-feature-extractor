from src.depthnet import DepthNet


class DepthPinnaNet(DepthNet):
    def __init__(self):
        super().__init__(input_channels=1, num_outputs=5)
