module TrajectoryTracking

export Networks, Prediction, Training
export NominalTrackingNet, StateResidualNet, PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet, TrackingNet, nominalnet, residualnet

"""
TrajectoryTracking

Submodules for trajectory-tracking neural networks and their training workflows.

Exports
- `Networks`
- `Prediction`
- `Training`
- `NominalTrackingNet`
- `StateResidualNet`
- `PredictiveResidualNet`
- `PredictiveDifferenceResidualNet`
- `PredictiveGainResidualNet`
- `PredictiveTrajectoryDifferenceResidualNet`
- `TrackingNet`
- `nominalnet`
- `residualnet`
"""

include("networks/Networks.jl")
include("prediction/Prediction.jl")
include("training/Training.jl")

using .Networks: NominalTrackingNet, StateResidualNet, PredictiveResidualNet, PredictiveDifferenceResidualNet, PredictiveGainResidualNet, PredictiveTrajectoryDifferenceResidualNet, TrackingNet, nominalnet, residualnet

end # module TrajectoryTracking
