from src.depthnet import DepthNet


class DepthHeadModel(DepthNet):
    def __init__(self, num_outputs=1, input_channels=1):
        super().__init__(num_outputs=num_outputs, input_channels=input_channels)
