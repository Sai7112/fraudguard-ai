import numpy as np
from train import choose_threshold

def test_perfect_ranking():
    y=np.array([0,0,1,1]); s=np.array([.1,.2,.8,.9])
    assert choose_threshold(y,s)==.8
