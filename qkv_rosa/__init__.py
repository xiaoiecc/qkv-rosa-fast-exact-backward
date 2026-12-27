"""Public training and stream APIs for hard QKV-ROSA on CPU."""

from conv_rosa_transformer.native_training import (
    make_options,
    training_backward_numpy,
    training_forward_numpy,
)
from conv_rosa_transformer.rosa_core import (
    build,
    credits_numpy,
    exact_stream_bit_credits,
    matching_stats,
    pack_bits,
)
from conv_rosa_transformer.rosa_layer import NBitQKVRosa
from conv_rosa_transformer.rosa_transformer import ConvRosaBlock, RosaTransformer
from conv_rosa_transformer.subset import SubsetQKVRosa, SubsetStep

__all__ = [
    "SubsetQKVRosa", "SubsetStep", "NBitQKVRosa", "ConvRosaBlock", "RosaTransformer",
    "build", "pack_bits", "matching_stats", "credits_numpy", "exact_stream_bit_credits",
    "make_options", "training_forward_numpy", "training_backward_numpy",
]
