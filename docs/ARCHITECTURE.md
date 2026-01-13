# IsaacLab Architecture Documentation

**Version:** 2.3.0
**Last Updated:** January 2026

## Table of Contents

1. [Overview](#overview)
2. [High-Level Architecture](#high-level-architecture)
3. [Technology Stack](#technology-stack)
4. [Package Structure](#package-structure)
5. [Core Components](#core-components)
6. [Environment Design Patterns](#environment-design-patterns)
7. [Asset Management](#asset-management)
8. [Sensor Systems](#sensor-systems)
9. [Actuator & Controller Systems](#actuator--controller-systems)
10. [Manager Framework](#manager-framework)
11. [Integration Points](#integration-points)

---

## Overview

Isaac Lab is a **GPU-accelerated, open-source framework** for robotics research workflows built on NVIDIA Isaac Sim. It provides a unified platform for:

- **Reinforcement Learning (RL)** - Training policies with vectorized environments
- **Imitation Learning (IL)** - Learning from demonstrations
- **Motion Planning** - Trajectory generation and control
- **Sim-to-Real Transfer** - Bridging simulation and real robots

### Key Design Principles

1. **GPU-First Architecture** - All computations leverage GPU parallelization via PyTorch and NVIDIA Warp
2. **Vectorized Environments** - Thousands of parallel environment instances for efficient training
3. **Configuration-Driven Design** - Behavior defined through dataclass configurations
4. **Modular Manager Pattern** - Decomposed MDP components for flexible task design
5. **USD Scene Representation** - Universal Scene Description for asset management

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Isaac Lab Framework                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐ │
│  │ isaaclab_rl │  │isaaclab_    │  │isaaclab_    │  │   isaaclab_mimic   │ │
│  │             │  │  tasks      │  │  assets     │  │ (Imitation Learn)  │ │
│  │ RL Wrappers │  │ Pre-built   │  │ Robot &     │  │                    │ │
│  │ - RSL-RL    │  │ Environments│  │ Sensor      │  │ - Data Generation  │ │
│  │ - SKRL     │  │ - Direct    │  │ Configs     │  │ - Motion Planning  │ │
│  │ - RL Games │  │ - Manager   │  │             │  │ - Robomimic        │ │
│  │ - SB3      │  │   Based     │  │             │  │                    │ │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘  └─────────┬──────────┘ │
│         │                │                │                    │            │
│         └────────────────┼────────────────┼────────────────────┘            │
│                          │                │                                 │
│                          ▼                ▼                                 │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                         isaaclab (Core Framework)                     │  │
│  │                                                                       │  │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────────────┐ │  │
│  │  │  envs   │ │ assets  │ │ sensors │ │managers │ │  controllers    │ │  │
│  │  │         │ │         │ │         │ │         │ │                 │ │  │
│  │  │RL/MARL  │ │Articul. │ │ Camera  │ │ Action  │ │ Diff IK         │ │  │
│  │  │Manager  │ │Rigid Obj│ │ Contact │ │ Observ. │ │ Op. Space       │ │  │
│  │  │Direct   │ │Deform.  │ │ IMU     │ │ Reward  │ │ RMP Flow        │ │  │
│  │  └─────────┘ │Gripper  │ │RayCast  │ │ Event   │ └─────────────────┘ │  │
│  │              └─────────┘ └─────────┘ │ Command │                     │  │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ │Curricul.│ ┌─────────────────┐ │  │
│  │  │  scene  │ │   sim   │ │terrains │ └─────────┘ │    actuators    │ │  │
│  │  │         │ │         │ │         │             │                 │ │  │
│  │  │Interact.│ │Sim Ctx  │ │Height   │ ┌─────────┐ │ Implicit PD     │ │  │
│  │  │Scene    │ │Spawners │ │Field    │ │ devices │ │ DC Motor        │ │  │
│  │  │Cloner   │ │Convertr │ │Trimesh  │ │         │ │ Neural Net      │ │  │
│  │  └─────────┘ │Schemas  │ └─────────┘ │Keyboard │ └─────────────────┘ │  │
│  │              └─────────┘             │Gamepad  │                     │  │
│  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ │Spacemse │ ┌─────────────────┐ │  │
│  │  │  utils  │ │   ui    │ │ markers │ │OpenXR   │ │       app       │ │  │
│  │  │         │ │         │ │         │ │Haply    │ │                 │ │  │
│  │  │Buffers  │ │Widgets  │ │Visual   │ └─────────┘ │ AppLauncher     │ │  │
│  │  │Noise    │ │XR Widgt │ │Markers  │             │ CLI Interface   │ │  │
│  │  │Config   │ └─────────┘ └─────────┘             └─────────────────┘ │  │
│  │  └─────────┘                                                         │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                      │                                      │
├──────────────────────────────────────┼──────────────────────────────────────┤
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                    NVIDIA Isaac Sim / Omniverse                       │  │
│  │                                                                       │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │  │
│  │  │  PhysX 5    │  │    USD      │  │ Omniverse   │  │  RTX       │  │  │
│  │  │  Physics    │  │   Scene     │  │    Kit      │  │  Renderer  │  │  │
│  │  │  Engine     │  │Description  │  │  Framework  │  │            │  │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                      │                                      │
├──────────────────────────────────────┼──────────────────────────────────────┤
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                          GPU / CUDA Backend                           │  │
│  │                                                                       │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  │  │
│  │  │   PyTorch   │  │NVIDIA Warp  │  │   CUDA      │  │   cuBLAS    │  │  │
│  │  │   Tensors   │  │  Kernels    │  │  Compute    │  │   cuDNN     │  │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Technology Stack

### Core Technologies

| Category | Technology | Purpose |
|----------|------------|---------|
| **Physics Engine** | NVIDIA PhysX 5 | Rigid body, articulation, soft body physics |
| **Scene Format** | USD (Universal Scene Description) | Scene representation and asset storage |
| **GPU Compute** | PyTorch (≥2.7), NVIDIA Warp | Tensor operations, custom GPU kernels |
| **Simulation Platform** | NVIDIA Isaac Sim (4.5-5.1) | Physics simulation runtime |
| **Graphics** | Omniverse RTX Renderer | Ray-traced rendering |

### Python Dependencies

```
Core:
├── numpy (<2.0)           # Numerical computing
├── torch (≥2.7)           # Deep learning & GPU tensors
├── scipy                  # Scientific computing
├── gymnasium (1.2.1)      # RL environment interface
└── warp-lang              # GPU kernels for physics

Machine Learning:
├── tensorboard            # Experiment logging
├── transformers           # Transformer models
├── onnx (≥1.18.0)        # Model export
└── einops                 # Tensor operations

RL Frameworks (Optional):
├── stable-baselines3      # Modular RL algorithms
├── skrl (≥1.4.3)         # Modular RL library
├── rl-games              # High-performance RL
└── rsl-rl-lib (3.1.2)    # Locomotion RL

Visualization:
├── matplotlib             # Plotting
├── trimesh                # 3D mesh processing
├── open3d                 # 3D data processing
└── moviepy                # Video recording
```

### Development Tools

| Tool | Version | Purpose |
|------|---------|---------|
| Black | 24.3.0 | Code formatting (120 char lines) |
| Flake8 | 7.0.0 | Linting |
| isort | 5.13.2 | Import sorting |
| pyright | latest | Static type checking |
| pytest | latest | Testing framework |
| Sphinx | latest | Documentation generation |

---

## Package Structure

```
IsaacLab/
├── source/
│   ├── isaaclab/                    # Core framework (v0.50.2)
│   │   ├── isaaclab/
│   │   │   ├── app/                 # Application launcher
│   │   │   ├── assets/              # Asset classes (Articulation, RigidObject)
│   │   │   ├── envs/                # Environment implementations
│   │   │   ├── managers/            # MDP component managers
│   │   │   ├── scene/               # Interactive scene management
│   │   │   ├── sensors/             # Sensor implementations
│   │   │   ├── actuators/           # Actuator models
│   │   │   ├── controllers/         # Motion controllers
│   │   │   ├── devices/             # Input device interfaces
│   │   │   ├── sim/                 # Simulation utilities
│   │   │   ├── terrains/            # Terrain generation
│   │   │   ├── markers/             # Visualization markers
│   │   │   ├── ui/                  # UI widgets
│   │   │   └── utils/               # Utility modules
│   │   ├── config/extension.toml
│   │   └── setup.py
│   │
│   ├── isaaclab_tasks/              # Task library (v0.11.9)
│   │   ├── isaaclab_tasks/
│   │   │   ├── direct/              # Direct workflow tasks
│   │   │   ├── manager_based/       # Manager-based tasks
│   │   │   │   ├── classic/         # Classic control (cartpole, etc.)
│   │   │   │   ├── locomotion/      # Legged locomotion
│   │   │   │   ├── manipulation/    # Arm manipulation
│   │   │   │   ├── navigation/      # Mobile navigation
│   │   │   │   └── locomanipulation/# Combined tasks
│   │   │   └── utils/
│   │   └── setup.py
│   │
│   ├── isaaclab_assets/             # Asset configurations (v0.50.2)
│   │   ├── isaaclab_assets/
│   │   │   ├── robots/              # Robot configurations
│   │   │   ├── sensors/             # Sensor configurations
│   │   │   └── data/                # Raw asset files
│   │   └── setup.py
│   │
│   ├── isaaclab_rl/                 # RL integrations (v0.31.2)
│   │   ├── isaaclab_rl/
│   │   │   ├── rsl_rl/              # RSL-RL wrapper
│   │   │   ├── rl_games/            # RL-Games wrapper
│   │   │   ├── sb3.py               # Stable Baselines 3
│   │   │   └── skrl.py              # SKRL wrapper
│   │   └── setup.py
│   │
│   └── isaaclab_mimic/              # Imitation learning (v0.0.2)
│       ├── isaaclab_mimic/
│       │   ├── envs/                # IL environments
│       │   ├── datagen/             # Data generation
│       │   └── motion_planners/     # Motion planning
│       └── setup.py
│
├── scripts/
│   ├── demos/                       # Visual demonstrations
│   ├── tutorials/                   # Tutorial scripts
│   ├── reinforcement_learning/      # RL training scripts
│   ├── imitation_learning/          # IL training scripts
│   └── tools/                       # Asset conversion tools
│
├── docs/                            # Sphinx documentation
├── docker/                          # Docker configurations
└── tools/                           # Testing utilities
```

---

## Core Components

### 1. AppLauncher (`isaaclab/app/app_launcher.py`)

The entry point for all Isaac Lab applications.

```python
# Usage Pattern
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# After import, use Isaac Lab modules
import isaaclab.sim as sim_utils
```

**Key Responsibilities:**
- Wraps `isaacsim.SimulationApp` for proper initialization
- Manages extension loading order (prevents segmentation faults)
- Configures rendering modes (GUI, headless, livestream)
- Parses environment variables and CLI arguments

### 2. SimulationContext (`isaaclab/sim/simulation_context.py`)

Singleton class controlling all simulation events.

```python
class SimulationContext:
    """Controls physics stepping, rendering, and simulation events."""

    # Core Operations
    def reset(self, soft: bool = False) -> None: ...
    def step(self, render: bool = True) -> None: ...
    def play(self) -> None: ...
    def pause(self) -> None: ...
    def stop(self) -> None: ...

    # Configuration
    def set_setting(self, name: str, value: Any) -> None: ...
    def get_physics_dt(self) -> float: ...
    def get_rendering_dt(self) -> float: ...
```

**Key Features:**
- Physics timestep and substep configuration
- Callback registration for simulation events
- Torch device/backend management
- Deterministic simulation settings

### 3. InteractiveScene (`isaaclab/scene/interactive_scene.py`)

Unified scene management for all simulation entities.

```python
@configclass
class InteractiveSceneCfg:
    """Configuration for interactive scene."""
    num_envs: int = 1
    env_spacing: float = 1.0
    replicate_physics: bool = True
    # Entity definitions...

class InteractiveScene:
    """Manages scene entities and environment cloning."""

    def __init__(self, cfg: InteractiveSceneCfg) -> None: ...

    # Entity Access
    @property
    def articulations(self) -> dict[str, Articulation]: ...
    @property
    def rigid_objects(self) -> dict[str, RigidObject]: ...
    @property
    def sensors(self) -> dict[str, SensorBase]: ...

    # Operations
    def reset(self, env_ids: Sequence[int] | None = None) -> None: ...
    def write_data_to_sim(self) -> None: ...
    def update(self, dt: float) -> None: ...
```

**Key Features:**
- Parses configuration to spawn entities (robots, objects, sensors, lights)
- Uses `GridCloner` for efficient environment replication
- Organizes entities by type for easy access
- Handles physics handle initialization on stage play

---

## Environment Design Patterns

### Pattern 1: Manager-Based Environment (Recommended)

Decomposes environment logic into specialized managers for maximum flexibility.

```
┌─────────────────────────────────────────────────────────────────┐
│                    ManagerBasedRLEnv                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                  InteractiveScene                        │   │
│  │  (Robots, Objects, Sensors, Terrains)                   │   │
│  └─────────────────────────────────────────────────────────┘   │
│                              │                                  │
│       ┌──────────────────────┼──────────────────────┐          │
│       ▼                      ▼                      ▼          │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐           │
│  │ Action  │  │Observ.  │  │ Reward  │  │Terminal.│           │
│  │ Manager │  │ Manager │  │ Manager │  │ Manager │           │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘           │
│       │            │            │            │                  │
│       ▼            ▼            ▼            ▼                  │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐           │
│  │ Command │  │  Event  │  │Curricul.│  │Recorder │           │
│  │ Manager │  │ Manager │  │ Manager │  │ Manager │           │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

**Configuration Example:**

```python
@configclass
class LocomotionEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for locomotion environment."""

    # Scene configuration
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096)

    # MDP Components
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    commands: CommandsCfg = CommandsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
```

**Advantages:**
- Modular and reusable components
- Configuration-driven behavior
- Easy to mix and match MDP terms
- Built-in curriculum learning support

### Pattern 2: Direct Environment

Single-class implementation for maximum control.

```python
class DirectRLEnv(gymnasium.Env):
    """Base class for direct RL environments."""

    # User implements these methods directly:
    def _setup_scene(self) -> None: ...
    def _pre_physics_step(self, actions: torch.Tensor) -> None: ...
    def _apply_action(self) -> None: ...
    def _get_observations(self) -> dict: ...
    def _get_rewards(self) -> torch.Tensor: ...
    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]: ...
    def _reset_idx(self, env_ids: Sequence[int]) -> None: ...
```

**Advantages:**
- Full control over implementation
- No abstraction overhead
- Better for highly specialized tasks
- Simpler mental model

### Comparison Matrix

| Feature | Manager-Based | Direct |
|---------|--------------|--------|
| Modularity | High | Low |
| Configuration | YAML/Python dataclass | Python code |
| Reusability | High (plug-and-play terms) | Low (copy-paste) |
| Learning Curve | Steeper | Gentler |
| Performance | Slight overhead | Minimal overhead |
| Best For | Complex tasks, research | Simple tasks, production |

---

## Asset Management

### Asset Hierarchy

```
AssetBase (Abstract)
├── Articulation          # Multi-body systems with joints
│   └── ArticulationData  # State buffers (joint pos, vel, etc.)
├── RigidObject           # Single rigid bodies
│   └── RigidObjectData
├── RigidObjectCollection # Multiple rigid bodies
├── DeformableObject      # Soft/deformable bodies
│   └── DeformableObjectData
└── SurfaceGripper        # Suction-based gripper
```

### Asset Lifecycle

```
1. Configuration Definition
   ┌─────────────────────────────────────┐
   │ ArticulationCfg(                    │
   │   prim_path="/World/Robot",         │
   │   spawn=UsdFileCfg(usd_path=...),   │
   │   init_state=InitStateCfg(...),     │
   │   actuators={"joints": ActCfg(...)},│
   │ )                                   │
   └─────────────────────────────────────┘
                    │
                    ▼
2. USD Stage Spawning
   ┌─────────────────────────────────────┐
   │ Spawner creates USD prims           │
   │ Physics schemas applied             │
   │ Materials configured                │
   └─────────────────────────────────────┘
                    │
                    ▼
3. Physics Handle Initialization (on play)
   ┌─────────────────────────────────────┐
   │ ArticulationView created            │
   │ Tensor buffers allocated            │
   │ GPU memory initialized              │
   └─────────────────────────────────────┘
                    │
                    ▼
4. Runtime Operations
   ┌─────────────────────────────────────┐
   │ set_joint_position_target(...)      │
   │ write_data_to_sim()                 │
   │ update(dt)                          │
   └─────────────────────────────────────┘
```

### Spawner System

Located in `isaaclab/sim/spawners/`:

| Spawner | Purpose | Example |
|---------|---------|---------|
| `shapes/` | Primitive shapes | Cubes, spheres, capsules |
| `meshes/` | Mesh geometries | Convex hulls, trimesh |
| `from_files/` | File imports | URDF, MJCF, USD, OBJ, STL |
| `lights/` | Lighting | Dome, distant, sphere lights |
| `materials/` | Materials | Physics and visual materials |
| `sensors/` | Sensor prims | Camera, contact sensors |

### Asset Converters

| Converter | Input | Output | Location |
|-----------|-------|--------|----------|
| UrdfConverter | URDF | USD | `sim/converters/urdf_converter.py` |
| MjcfConverter | MJCF | USD | `sim/converters/mjcf_converter.py` |
| MeshConverter | OBJ/STL/FBX | USD | `sim/converters/mesh_converter.py` |

---

## Sensor Systems

### Sensor Architecture

```
SensorBase (Abstract)
├── Camera                 # RGB, depth, segmentation
├── ContactSensor          # Contact forces and normals
├── Imu                    # Acceleration, angular velocity
├── RayCaster              # Warp-based raycasting
│   └── RayCasterCamera    # Pattern-based ray casting
├── FrameTransformer       # Relative pose tracking
└── TiledCamera            # Multi-camera tiled rendering
```

### Sensor Categories

| Category | Type | Implementation |
|----------|------|----------------|
| **USD Prim** | Camera | Native Isaac Sim cameras |
| **USD Schema** | ContactSensor, IMU, FrameTransformer | Applied as schemas to existing prims |
| **Custom Python** | RayCaster | Warp GPU kernels |

### Sensor Data Flow

```
Simulation Step
      │
      ▼
┌─────────────────┐
│ sensor.update() │  ← Called by scene/environment
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Read from       │  ← Physics buffers, render buffers
│ simulation      │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Process data    │  ← Transformations, filtering
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Store in        │  ← sensor.data.* tensors
│ data buffers    │
└─────────────────┘
```

---

## Actuator & Controller Systems

### Actuator Models

```
ActuatorBase (Abstract)
├── Implicit Actuators (Physics engine PD)
│   ├── ImplicitActuator       # Direct PD control
│   └── IdealPDActuator        # Ideal PD (no saturation)
│
├── Explicit Physics-Based
│   ├── DCMotor                # DC motor dynamics
│   ├── DelayedPDActuator      # PD with delay modeling
│   └── RemotizedPDActuator    # Bandwidth-limited PD
│
└── Neural Network-Based
    ├── ActuatorNetMLP         # Learned MLP actuator
    └── ActuatorNetLSTM        # Learned LSTM actuator
```

### Controller Hierarchy

| Controller | Type | Use Case |
|------------|------|----------|
| `DifferentialIKController` | Inverse Kinematics | End-effector position control |
| `OperationalSpaceController` | Task-space Control | Force/impedance control |
| `RMPFlowController` | Motion Planning | Obstacle avoidance |
| `JointImpedanceController` | Joint-space | Compliant control |

### Control Pipeline

```
User Action (Task-space or Joint-space)
           │
           ▼
┌─────────────────────────┐
│   Action Manager        │  ← Processes action terms
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Controller (optional) │  ← IK, Task-space conversion
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Actuator Model        │  ← Motor dynamics, delays
└───────────┬─────────────┘
            │
            ▼
┌─────────────────────────┐
│   Physics Engine        │  ← Joint drives applied
└─────────────────────────┘
```

---

## Manager Framework

### Manager Types and Responsibilities

| Manager | File | Purpose |
|---------|------|---------|
| `ActionManager` | `managers/action_manager.py` | Process raw actions → asset commands |
| `ObservationManager` | `managers/observation_manager.py` | Compute observations from state |
| `RewardManager` | `managers/reward_manager.py` | Calculate reward signals |
| `TerminationManager` | `managers/termination_manager.py` | Compute done/truncated flags |
| `CommandManager` | `managers/command_manager.py` | Generate goal commands |
| `EventManager` | `managers/event_manager.py` | Handle resets, randomization |
| `CurriculumManager` | `managers/curriculum_manager.py` | Adjust task difficulty |
| `RecorderManager` | `managers/recorder_manager.py` | Record simulation data |

### Manager Term Configuration

Managers use "terms" - callable functions with configuration:

```python
@configclass
class RewardsCfg:
    """Reward terms configuration."""

    # Each term: (function, weight, params)
    track_velocity = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=1.0,
        params={"std": 0.25}
    )

    alive_bonus = RewTerm(
        func=mdp.is_alive,
        weight=0.1
    )

    action_penalty = RewTerm(
        func=mdp.action_l2,
        weight=-0.01
    )
```

### MDP Term Library (`isaaclab/envs/mdp/`)

```
mdp/
├── actions/          # Action implementations
│   ├── joint_actions.py
│   ├── task_space_actions.py
│   └── binary_actions.py
│
├── observations/     # Observation functions
│   ├── observations.py
│   └── ...
│
├── rewards/          # Reward functions
│   └── rewards.py
│
├── terminations/     # Termination conditions
│   └── terminations.py
│
├── events/           # Reset and randomization
│   └── events.py
│
├── commands/         # Command generators
│   ├── velocity_command.py
│   ├── pose_command.py
│   └── ...
│
└── curriculums/      # Curriculum functions
    └── curriculums.py
```

---

## Integration Points

### RL Framework Integration

```
┌────────────────────────────────────────────────────────────────┐
│                    RL Training Pipeline                        │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│  ┌──────────────┐      ┌──────────────┐     ┌──────────────┐  │
│  │  RSL-RL      │      │   SKRL       │     │  RL-Games    │  │
│  │  isaaclab_rl/│      │  isaaclab_rl/│     │ isaaclab_rl/ │  │
│  │  rsl_rl/     │      │  skrl.py     │     │ rl_games/    │  │
│  └──────┬───────┘      └──────┬───────┘     └──────┬───────┘  │
│         │                     │                    │           │
│         └─────────────────────┼────────────────────┘           │
│                               │                                │
│                               ▼                                │
│  ┌────────────────────────────────────────────────────────┐   │
│  │              IsaacLabEnv Wrapper                        │   │
│  │  (Converts gymnasium API to RL framework format)        │   │
│  └────────────────────────────────────────────────────────┘   │
│                               │                                │
│                               ▼                                │
│  ┌────────────────────────────────────────────────────────┐   │
│  │              ManagerBasedRLEnv / DirectRLEnv            │   │
│  │                    (Gymnasium API)                       │   │
│  └────────────────────────────────────────────────────────┘   │
│                                                                │
└────────────────────────────────────────────────────────────────┘
```

### Hydra Configuration System

```yaml
# config/train.yaml
defaults:
  - _self_
  - env: locomotion/anymal_c

# Training parameters
seed: 42
num_envs: 4096
max_iterations: 1000

# Environment overrides
env:
  scene:
    num_envs: ${num_envs}
  rewards:
    track_velocity:
      weight: 1.5
```

### Multi-GPU Training

```
┌─────────────────────────────────────────────────────────────┐
│                   Distributed Training                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐       │
│  │  GPU 0  │  │  GPU 1  │  │  GPU 2  │  │  GPU 3  │       │
│  │ 1024env │  │ 1024env │  │ 1024env │  │ 1024env │       │
│  └────┬────┘  └────┬────┘  └────┬────┘  └────┬────┘       │
│       │            │            │            │              │
│       └────────────┴────────────┴────────────┘              │
│                          │                                  │
│                          ▼                                  │
│               ┌─────────────────────┐                       │
│               │  Gradient Sync      │                       │
│               │  (NCCL AllReduce)   │                       │
│               └─────────────────────┘                       │
│                                                             │
└─────────────────────────────────────────────────────────────┘

# Launch command
python train.py --multi-gpu --num-gpus 4
```

---

## Summary

Isaac Lab provides a comprehensive, GPU-accelerated robotics simulation framework with:

1. **Layered Architecture** - Clean separation between simulation backend and task definition
2. **Flexible Environment Patterns** - Manager-based for modularity, Direct for simplicity
3. **Rich Asset Library** - 16+ robot models with pre-configured actuators
4. **Comprehensive Sensor Suite** - Cameras, IMU, contact sensors, ray casters
5. **Multiple RL Framework Support** - RSL-RL, SKRL, RL-Games, Stable Baselines 3
6. **Production-Ready Tools** - Docker, multi-GPU, Hydra configuration

The modular design enables rapid prototyping while maintaining performance for large-scale training with thousands of parallel environments.
