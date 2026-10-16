"""Continuous convolutional neural network (CCNN) baseline.

Minimal port of the CCNN used as the shot-classification ("BC") baseline of
the paper: the continuous-kernel convolutional network of Arnold et al. as
reimplemented in fusion-dp (``fusion-dp/models/resnet.py``,
``fusion-dp/models/modules/s4_block.py`` and ``fusion-dp/ckconv``), plus the
prefix-final scoring of ``scripts/prefix_final_inference.py``.  Only the
exact configuration of the paper's runs is implemented (ResNet of two
pre-norm S4-style blocks, 18 channels, causal ``SeparableFlexConv`` with a
MAGNet kernel and a Gaussian mask, FFT convolution for kernels longer than 50
samples).

Modules:

* :mod:`~heep.models.ccnn.functional` - causal depthwise (FFT) convolution;
* :mod:`~heep.models.ccnn.magnet` - MAGNet kernel network;
* :mod:`~heep.models.ccnn.flexconv` - ``SeparableFlexConv``;
* :mod:`~heep.models.ccnn.network` - :class:`CCNN` (``ResNet_sequence``);
* :mod:`~heep.models.ccnn.prefix` - prefix-final scores and
  :class:`CCNNClassifier` (``heep`` batch interface).

Licence of the original code (fusion-dp / ckconv), which applies to the
derived code in this subpackage::

    MIT License

    Copyright (c) 2022 David Knigge

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from .flexconv import SeparableFlexConv
from .network import CCNN, DEFAULT_CCNN_CONFIG, S4Block
from .prefix import (
    MIN_PREFIX_LENGTH,
    PREFIX_BATCH_SIZE,
    CCNNClassifier,
    prefix_final_logits,
    prefix_final_probabilities,
)

__all__ = [
    "CCNN",
    "CCNNClassifier",
    "DEFAULT_CCNN_CONFIG",
    "MIN_PREFIX_LENGTH",
    "PREFIX_BATCH_SIZE",
    "S4Block",
    "SeparableFlexConv",
    "prefix_final_logits",
    "prefix_final_probabilities",
]
