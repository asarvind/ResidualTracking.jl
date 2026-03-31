module Training

"""
Training

Training utilities for trajectory-tracking neural networks.
"""

export gradients, train!

include("gradients.jl")
include("train.jl")

end # module Training
