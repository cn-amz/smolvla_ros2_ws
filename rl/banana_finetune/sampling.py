"""Keep the paired BC stream independent of additional on-policy draws."""
import numpy as np

class Draws:
    def __init__(self,seed):
        self.demo_rng=np.random.default_rng(seed)
        self.online_rng=np.random.default_rng(seed+1_000_000)
    def demo(self,total):return int(self.demo_rng.integers(total))
    def online(self,total):return int(self.online_rng.integers(total))
    def state(self):return {'demo':self.demo_rng.bit_generator.state,'online':self.online_rng.bit_generator.state}
