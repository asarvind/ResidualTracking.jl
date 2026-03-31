using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(PackageSpec(path=joinpath(@__DIR__, "..")))
Pkg.instantiate()

using Documenter
using ResidualTracking

makedocs(
    sitename = "ResidualTracking",
    modules = [ResidualTracking],
    format = Documenter.HTML(
        prettyurls = false,
        collapselevel = 1,
        edit_link = "main",
        assets = ["assets/figures.css"],
    ),
    checkdocs = :exports,
    pages = [
        "Home" => "index.md",
        "Transformers" => [
            "TransformerNet" => "Transformers/TransformerNet.md",
            "Layers" => [
                "TransformerLayer" => "Transformers/Layers/TransformerLayer.md",
            ],
        ],
        "ControlSystems" => [
            "DiscreteSystem" => "ControlSystems/DiscreteSystem.md",
        ],
        "TrajectoryTracking" => [
            "Tracking Networks" => "TrajectoryTracking/TrajectoryTracking.md",
            "Prediction" => "TrajectoryTracking/Prediction.md",
            "Training" => [
                "Gradients" => "TrajectoryTracking/Gradients.md",
                "train!" => "TrajectoryTracking/Train.md",
            ],
        ],
        "Tutorials" => [
            "TrajectoryTracking" => [
                "Setup" => "Tutorials/TrajectoryTracking/Setup.md",
                "Car" => [
                    "Overview" => "Tutorials/TrajectoryTracking/CarTracking.md",
                    "Nominal Data Iterator" => "Tutorials/TrajectoryTracking/NominalDataIterator.md",
                    "Residual Data Iterator" => "Tutorials/TrajectoryTracking/ResidualDataIterator.md",
                ],
                "Robot Arm" => [
                    "Overview" => "Tutorials/TrajectoryTracking/RobotArmTracking.md",
                    "Nominal Data Iterator" => "Tutorials/TrajectoryTracking/RobotArmNominalDataIterator.md",
                    "Residual Data Iterator" => "Tutorials/TrajectoryTracking/RobotArmResidualDataIterator.md",
                ],
                "Quadcopter" => [
                    "Overview" => "Tutorials/TrajectoryTracking/QuadcopterTracking.md",
                    "Nominal Data Iterator" => "Tutorials/TrajectoryTracking/QuadcopterNominalDataIterator.md",
                    "Residual Data Iterator" => "Tutorials/TrajectoryTracking/QuadcopterResidualDataIterator.md",
                ],
            ],
        ],
    ],
)
