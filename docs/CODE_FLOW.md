# IsaacLab Code Flow Documentation

**Version:** 2.3.0
**Last Updated:** January 2026

## Table of Contents

1. [Application Startup Flow](#application-startup-flow)
2. [Simulation Initialization](#simulation-initialization)
3. [Environment Creation Flow](#environment-creation-flow)
4. [Main Simulation Loop](#main-simulation-loop)
5. [Action Processing Pipeline](#action-processing-pipeline)
6. [Observation Computation Pipeline](#observation-computation-pipeline)
7. [Reset Flow](#reset-flow)
8. [RL Training Loop Integration](#rl-training-loop-integration)
9. [Asset Loading Flow](#asset-loading-flow)
10. [Sensor Update Flow](#sensor-update-flow)

---

## Application Startup Flow

### Entry Point Sequence

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Application Startup Flow                              │
└─────────────────────────────────────────────────────────────────────────────┘

User Script (train.py, play.py, etc.)
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Parse Arguments                                                          │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ parser = argparse.ArgumentParser()                                   │ │
│    │ AppLauncher.add_app_launcher_args(parser)  # Add Isaac Lab args      │ │
│    │ args = parser.parse_args()                                           │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. AppLauncher Initialization                                               │
│    File: source/isaaclab/isaaclab/app/app_launcher.py                       │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ app_launcher = AppLauncher(args)                                     │ │
│    │                                                                       │ │
│    │ Internal Steps:                                                       │ │
│    │ ├─ Parse environment variables (HEADLESS, LIVESTREAM, etc.)          │ │
│    │ ├─ Configure extension loading order                                  │ │
│    │ ├─ Create isaacsim.SimulationApp instance                            │ │
│    │ ├─ Enable required extensions (physics, RTX, etc.)                   │ │
│    │ └─ Store reference: app_launcher.app = simulation_app                │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Import Isaac Lab Modules (AFTER AppLauncher)                             │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # These imports MUST come after AppLauncher initialization           │ │
│    │ import isaaclab.sim as sim_utils                                     │ │
│    │ from isaaclab.envs import ManagerBasedRLEnv                          │ │
│    │ from isaaclab_tasks.manager_based.locomotion import LocomotionEnvCfg │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Environment/Simulation Setup                                             │
│    (See subsequent flow diagrams)                                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

### AppLauncher Detailed Flow

```python
# File: source/isaaclab/isaaclab/app/app_launcher.py

class AppLauncher:
    def __init__(self, launcher_args, ...):
        # 1. Resolve arguments from multiple sources
        self._resolve_app_config(launcher_args)

        # 2. Configure experience file for rendering mode
        #    - headless.kit, kit_renderer.kit, livestream.kit
        experience_file = self._get_experience_file()

        # 3. Create SimulationApp with configuration
        from isaacsim import SimulationApp
        self._app = SimulationApp(config_dict, experience=experience_file)

        # 4. Enable required extensions in correct order
        self._enable_extensions()

        # 5. Configure viewport and renderer
        self._configure_rendering()
```

---

## Simulation Initialization

### SimulationContext Setup

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     SimulationContext Initialization                         │
│               File: source/isaaclab/isaaclab/sim/simulation_context.py      │
└─────────────────────────────────────────────────────────────────────────────┘

Environment Creation
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Get/Create SimulationContext (Singleton)                                 │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ sim = SimulationContext(                                             │ │
│    │     cfg=SimulationCfg(                                               │ │
│    │         dt=1/120,              # Physics timestep                    │ │
│    │         substeps=2,            # Physics substeps                    │ │
│    │         gravity=(0, 0, -9.81), # Gravity vector                      │ │
│    │         device="cuda:0",       # Compute device                      │ │
│    │     )                                                                │ │
│    │ )                                                                    │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. Physics Scene Configuration                                              │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Apply physics settings to USD stage                                │ │
│    │ physx_scene_api.GetGravityDirectionAttr().Set(...)                   │ │
│    │ physx_scene_api.GetGravityMagnitudeAttr().Set(...)                   │ │
│    │ physx_scene_api.GetTimeStepsPerSecondAttr().Set(...)                 │ │
│    │                                                                       │ │
│    │ # Configure solver parameters                                        │ │
│    │ physx_scene_api.GetSolverTypeAttr().Set("TGS")  # Temporal Gauss-S.  │ │
│    │ physx_scene_api.GetBroadphaseTypeAttr().Set("GPU")                   │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Register Stage Callbacks                                                 │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ timeline.get_timeline_interface().get_timeline_event_stream()        │ │
│    │   .create_subscription_to_pop(self._on_timeline_event)               │ │
│    │                                                                       │ │
│    │ Events:                                                              │ │
│    │ ├─ PLAY  → Initialize physics handles, start stepping               │ │
│    │ ├─ PAUSE → Suspend physics                                           │ │
│    │ └─ STOP  → Clean up resources                                        │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Torch Backend Configuration                                              │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ torch.backends.cuda.matmul.allow_tf32 = True                        │ │
│    │ torch.backends.cudnn.allow_tf32 = True                              │ │
│    │ torch.backends.cudnn.deterministic = False                          │ │
│    │ torch.backends.cudnn.benchmark = False                              │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Environment Creation Flow

### Manager-Based Environment Initialization

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    ManagerBasedRLEnv Creation Flow                          │
│           File: source/isaaclab/isaaclab/envs/manager_based_rl_env.py       │
└─────────────────────────────────────────────────────────────────────────────┘

gym.make("Isaac-Locomotion-v0") or ManagerBasedRLEnv(cfg)
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Configuration Validation                                                 │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def __init__(self, cfg: ManagerBasedRLEnvCfg):                       │ │
│    │     # Validate configuration                                         │ │
│    │     cfg.scene.num_envs = cfg.scene.num_envs or 1                     │ │
│    │     cfg.sim.dt = cfg.sim.dt or 1/60                                  │ │
│    │     cfg.decimation = cfg.decimation or 1                             │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. SimulationContext Setup                                                  │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ self.sim = SimulationContext(cfg.sim)                                │ │
│    │ self.sim.set_camera_view(...)  # Set default camera                  │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Interactive Scene Creation                                               │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ self.scene = InteractiveScene(cfg.scene)                             │ │
│    │                                                                       │ │
│    │ Internal Steps:                                                       │ │
│    │ ├─ Parse scene config for entities                                   │ │
│    │ ├─ Create GridCloner for environment replication                     │ │
│    │ ├─ Spawn assets (robots, objects, lights)                            │ │
│    │ ├─ Clone environments across grid                                    │ │
│    │ └─ Apply collision filtering between environments                    │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Manager Initialization                                                   │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Create managers for MDP components                                 │ │
│    │ self.action_manager = ActionManager(cfg.actions, self)               │ │
│    │ self.observation_manager = ObservationManager(cfg.observations, self)│ │
│    │ self.reward_manager = RewardManager(cfg.rewards, self)               │ │
│    │ self.termination_manager = TerminationManager(cfg.terminations, self)│ │
│    │ self.command_manager = CommandManager(cfg.commands, self)            │ │
│    │ self.event_manager = EventManager(cfg.events, self)                  │ │
│    │ self.curriculum_manager = CurriculumManager(cfg.curriculum, self)    │ │
│    │ self.recorder_manager = RecorderManager(cfg.recorders, self)         │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Gymnasium Space Definition                                               │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Define observation and action spaces                               │ │
│    │ self.observation_space = self.observation_manager.get_obs_space()    │ │
│    │ self.action_space = self.action_manager.get_action_space()           │ │
│    │ self.single_observation_space = ...                                  │ │
│    │ self.single_action_space = ...                                       │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. Buffer Allocation                                                        │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Allocate episode tracking buffers                                  │ │
│    │ self.episode_length_buf = torch.zeros(num_envs, device=device)       │ │
│    │ self.reset_buf = torch.zeros(num_envs, dtype=torch.bool, ...)        │ │
│    │ self.reset_terminated = torch.zeros(...)                             │ │
│    │ self.reset_time_outs = torch.zeros(...)                              │ │
│    │                                                                       │ │
│    │ # Allocate reward buffers                                            │ │
│    │ self.reward_buf = torch.zeros(num_envs, device=device)               │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 7. Start Simulation                                                         │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ self.sim.reset()  # Initialize stage                                 │ │
│    │ self.sim.play()   # Start physics (triggers handle creation)         │ │
│    │                                                                       │ │
│    │ # Trigger startup events (domain randomization)                      │ │
│    │ self.event_manager.apply(mode="startup")                             │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 8. Initial Reset                                                            │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Reset all environments                                             │ │
│    │ self.reset()                                                         │ │
│    │                                                                       │ │
│    │ # Environment ready for step() calls                                 │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### InteractiveScene Creation Detail

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    InteractiveScene Creation Detail                          │
│              File: source/isaaclab/isaaclab/scene/interactive_scene.py      │
└─────────────────────────────────────────────────────────────────────────────┘

InteractiveScene(cfg)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 1. Parse Configuration for Entity Types                       │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ for attr_name in dir(cfg):                              ││
│    │     attr = getattr(cfg, attr_name)                      ││
│    │     if isinstance(attr, AssetBaseCfg):                  ││
│    │         # Robot, object configurations                   ││
│    │         self._asset_cfgs[attr_name] = attr              ││
│    │     elif isinstance(attr, SensorBaseCfg):               ││
│    │         # Sensor configurations                          ││
│    │         self._sensor_cfgs[attr_name] = attr             ││
│    │     elif isinstance(attr, TerrainImporterCfg):          ││
│    │         self._terrain_cfg = attr                         ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 2. Create Environment Grid Layout                             │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ from omni.isaac.cloner import GridCloner                ││
│    │                                                          ││
│    │ cloner = GridCloner(spacing=cfg.env_spacing)            ││
│    │ cloner.define_base_env("/World/envs")                   ││
│    │                                                          ││
│    │ # Calculate grid positions for N environments           ││
│    │ env_origins = cloner.generate_positions(num_envs)       ││
│    │ # Returns: [(x0,y0,z0), (x1,y1,z1), ...]               ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 3. Spawn Assets in Base Environment                           │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ # Spawn each configured asset                           ││
│    │ for name, asset_cfg in self._asset_cfgs.items():        ││
│    │     # Create USD prim using spawner                     ││
│    │     asset_cfg.spawn.func(                               ││
│    │         prim_path="/World/envs/env_0/" + name,          ││
│    │         cfg=asset_cfg.spawn,                            ││
│    │     )                                                    ││
│    │                                                          ││
│    │ # Example spawners used:                                 ││
│    │ # - UsdFileCfg → from_files.spawn_from_usd()           ││
│    │ # - UrdfFileCfg → from_files.spawn_from_urdf()         ││
│    │ # - CuboidCfg → shapes.spawn_cuboid()                  ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 4. Clone Environments                                         │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ # Replicate base environment N times                    ││
│    │ cloner.clone(                                           ││
│    │     source_prim_path="/World/envs/env_0",               ││
│    │     prim_paths=[f"/World/envs/env_{i}"                  ││
│    │                 for i in range(num_envs)],              ││
│    │     replicate_physics=cfg.replicate_physics,            ││
│    │ )                                                        ││
│    │                                                          ││
│    │ # If replicate_physics=True: Use GPU instancing         ││
│    │ # If replicate_physics=False: Independent copies        ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 5. Apply Collision Filtering                                  │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ # Prevent collisions between different environments     ││
│    │ cloner.filter_collisions(                               ││
│    │     physx_scene_path="/physicsScene",                   ││
│    │     collision_root_path="/World/envs",                  ││
│    │     prim_paths=[...],                                   ││
│    │     global_paths=["/World/ground"],  # Shared terrain   ││
│    │ )                                                        ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 6. Create Asset/Sensor Instances                              │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ # Create Python objects wrapping USD prims              ││
│    │ for name, cfg in self._asset_cfgs.items():              ││
│    │     if isinstance(cfg, ArticulationCfg):                ││
│    │         self._articulations[name] = Articulation(cfg)   ││
│    │     elif isinstance(cfg, RigidObjectCfg):               ││
│    │         self._rigid_objects[name] = RigidObject(cfg)    ││
│    │                                                          ││
│    │ for name, cfg in self._sensor_cfgs.items():             ││
│    │     self._sensors[name] = cfg.class_type(cfg)           ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
```

---

## Main Simulation Loop

### Step Function Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           env.step(actions) Flow                             │
│           File: source/isaaclab/isaaclab/envs/manager_based_rl_env.py       │
└─────────────────────────────────────────────────────────────────────────────┘

RL Algorithm calls env.step(actions)
                │
                │ actions: torch.Tensor [num_envs, action_dim]
                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Pre-Physics Step                                                         │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def step(self, action: torch.Tensor):                                │ │
│    │     # Process raw actions through action manager                     │ │
│    │     self.action_manager.process_action(action)                       │ │
│    │                                                                       │ │
│    │     # Store for observation if needed                                │ │
│    │     self._previous_action = action.clone()                           │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. Physics Stepping Loop (Decimation)                                       │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ for _ in range(self.cfg.decimation):                                 │ │
│    │     # Apply processed actions to assets                              │ │
│    │     self.scene.write_data_to_sim()                                   │ │
│    │                                                                       │ │
│    │     # Step physics simulation                                        │ │
│    │     self.sim.step(render=False)                                      │ │
│    │                                                                       │ │
│    │     # Update scene state (read from physics)                         │ │
│    │     self.scene.update(dt=self.physics_dt)                            │ │
│    │                                                                       │ │
│    │ # Single render call after all physics steps                         │ │
│    │ if self.sim.is_rendering():                                          │ │
│    │     self.sim.render()                                                │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│    Note: decimation controls ratio of physics_dt to control_dt              │
│    Example: decimation=4, physics_dt=1/120 → control_dt=1/30               │
└─────────────────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Post-Physics Step                                                        │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Increment episode counters                                         │ │
│    │ self.episode_length_buf += 1                                         │ │
│    │                                                                       │ │
│    │ # Compute rewards                                                    │ │
│    │ self.reward_buf = self.reward_manager.compute(dt=self.step_dt)       │ │
│    │                                                                       │ │
│    │ # Compute termination conditions                                     │ │
│    │ self.reset_terminated = self.termination_manager.compute()           │ │
│    │ self.reset_time_outs = (self.episode_length_buf >=                   │ │
│    │                         self.max_episode_length)                     │ │
│    │ self.reset_buf = self.reset_terminated | self.reset_time_outs        │ │
│    │                                                                       │ │
│    │ # Update commands (e.g., resample velocity targets)                  │ │
│    │ self.command_manager.compute(dt=self.step_dt)                        │ │
│    │                                                                       │ │
│    │ # Apply curriculum                                                   │ │
│    │ self.curriculum_manager.compute(env_ids=reset_env_ids)               │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Handle Resets                                                            │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Find environments that need reset                                  │ │
│    │ reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)   │ │
│    │                                                                       │ │
│    │ if len(reset_env_ids) > 0:                                           │ │
│    │     self._reset_idx(reset_env_ids)                                   │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Compute Observations                                                     │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Compute all observation groups                                     │ │
│    │ self.obs_buf = self.observation_manager.compute()                    │ │
│    │                                                                       │ │
│    │ # Returns dict: {"policy": tensor, "critic": tensor, ...}            │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. Record Data (Optional)                                                   │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ self.recorder_manager.record_post_step()                             │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
                │
                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 7. Return Gymnasium Tuple                                                   │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ return (                                                             │ │
│    │     self.obs_buf,           # Dict of observation tensors            │ │
│    │     self.reward_buf,        # [num_envs] rewards                     │ │
│    │     self.reset_terminated,  # [num_envs] terminated flags            │ │
│    │     self.reset_time_outs,   # [num_envs] truncated flags             │ │
│    │     self.extras,            # Additional info dict                   │ │
│    │ )                                                                    │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Physics Step Detail

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         self.sim.step() Detail                              │
│              File: source/isaaclab/isaaclab/sim/simulation_context.py       │
└─────────────────────────────────────────────────────────────────────────────┘

sim.step(render=True)
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 1. Pre-Step Processing                                        │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ # Execute registered pre-step callbacks                 ││
│    │ for callback in self._pre_step_callbacks:               ││
│    │     callback(dt=self._physics_dt)                       ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 2. Physics Simulation Step                                    │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ # Advance physics by configured timestep                ││
│    │ self._physics_context.step(                             ││
│    │     elapsed_time=self._physics_dt,                      ││
│    │     current_time=self._current_time,                    ││
│    │ )                                                        ││
│    │                                                          ││
│    │ # Internal substeps handled by PhysX                    ││
│    │ # GPU tensor operations for all environments            ││
│    │ self._current_time += self._physics_dt                  ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 3. Post-Step Processing                                       │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ # Execute registered post-step callbacks                ││
│    │ for callback in self._post_step_callbacks:              ││
│    │     callback(dt=self._physics_dt)                       ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ 4. Rendering (if enabled)                                     │
│    ┌─────────────────────────────────────────────────────────┐│
│    │ if render:                                              ││
│    │     self._app.update()  # RTX render pass               ││
│    └─────────────────────────────────────────────────────────┘│
└───────────────────────────────────────────────────────────────┘
```

---

## Action Processing Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Action Processing Pipeline                            │
│             File: source/isaaclab/isaaclab/managers/action_manager.py       │
└─────────────────────────────────────────────────────────────────────────────┘

Raw Action Tensor from RL Policy
[num_envs, total_action_dim]
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Action Manager: process_action()                                         │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def process_action(self, action: torch.Tensor):                      │ │
│    │     # Store raw action                                               │ │
│    │     self._action = action.clone()                                    │ │
│    │                                                                       │ │
│    │     # Split action tensor across terms                               │ │
│    │     idx = 0                                                          │ │
│    │     for term in self._terms.values():                                │ │
│    │         term_action = action[:, idx:idx + term.action_dim]           │ │
│    │         term.process_actions(term_action)                            │ │
│    │         idx += term.action_dim                                       │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              │ Per action term (e.g., JointPositionAction)
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. Action Term: process_actions()                                           │
│    File: source/isaaclab/isaaclab/envs/mdp/actions/joint_actions.py         │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ class JointPositionAction(ActionTerm):                               │ │
│    │     def process_actions(self, actions: torch.Tensor):                │ │
│    │         # Scale actions from [-1, 1] to joint limits                 │ │
│    │         self._processed_actions = self._scale * actions + self._offset│ │
│    │                                                                       │ │
│    │         # Apply to asset (stored in buffer)                          │ │
│    │         self._asset.set_joint_position_target(                       │ │
│    │             self._processed_actions,                                 │ │
│    │             joint_ids=self._joint_ids,                               │ │
│    │         )                                                            │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              │ Stored in asset command buffer
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Asset: set_joint_position_target()                                       │
│    File: source/isaaclab/isaaclab/assets/articulation/articulation.py       │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def set_joint_position_target(self, target, joint_ids=None, ...):    │ │
│    │     # Store in command buffer (NOT applied yet)                      │ │
│    │     self._data.joint_pos_target[:, joint_ids] = target               │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              │ Applied during scene.write_data_to_sim()
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Scene: write_data_to_sim()                                               │
│    File: source/isaaclab/isaaclab/scene/interactive_scene.py                │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def write_data_to_sim(self):                                         │ │
│    │     for articulation in self._articulations.values():                │ │
│    │         articulation.write_data_to_sim()                             │ │
│    │     for rigid_object in self._rigid_objects.values():                │ │
│    │         rigid_object.write_data_to_sim()                             │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Articulation: write_data_to_sim()                                        │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def write_data_to_sim(self):                                         │ │
│    │     # Apply through actuator model                                   │ │
│    │     for actuator in self._actuators.values():                        │ │
│    │         # Compute actual joint commands (includes motor dynamics)    │ │
│    │         joint_commands = actuator.compute(                           │ │
│    │             joint_pos_target=self._data.joint_pos_target,            │ │
│    │             joint_vel_target=self._data.joint_vel_target,            │ │
│    │             joint_pos=self._data.joint_pos,                          │ │
│    │             joint_vel=self._data.joint_vel,                          │ │
│    │         )                                                            │ │
│    │                                                                       │ │
│    │     # Write to physics engine                                        │ │
│    │     self._view.set_joint_position_targets(...)                       │ │
│    │     # or set_joint_velocity_targets() / set_joint_efforts()          │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 6. Physics Engine (PhysX)                                                   │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Joint drives apply torques during physics step                     │ │
│    │ # PD control: torque = Kp * (target - pos) + Kd * (0 - vel)         │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Task-Space Action Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      Task-Space Action Processing                            │
│       File: source/isaaclab/isaaclab/envs/mdp/actions/task_space_actions.py │
└─────────────────────────────────────────────────────────────────────────────┘

Task-Space Command (e.g., end-effector delta pose)
[num_envs, 6]  (dx, dy, dz, droll, dpitch, dyaw)
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. DifferentialInverseKinematicsAction                                      │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ class DifferentialInverseKinematicsAction(ActionTerm):               │ │
│    │     def process_actions(self, actions):                              │ │
│    │         # Get current end-effector pose                              │ │
│    │         ee_pos, ee_rot = self._get_ee_pose()                         │ │
│    │                                                                       │ │
│    │         # Compute target pose from delta                             │ │
│    │         target_pos = ee_pos + actions[:, :3]                         │ │
│    │         target_rot = quat_mul(ee_rot, actions[:, 3:])                │ │
│    │                                                                       │ │
│    │         # Run differential IK                                        │ │
│    │         jacobian = self._compute_jacobian()                          │ │
│    │         joint_delta = self._controller.compute(                      │ │
│    │             target_pos, target_rot, jacobian                         │ │
│    │         )                                                            │ │
│    │                                                                       │ │
│    │         # Apply joint position targets                               │ │
│    │         joint_targets = current_joint_pos + joint_delta              │ │
│    │         self._asset.set_joint_position_target(joint_targets)         │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Observation Computation Pipeline

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Observation Computation Pipeline                         │
│          File: source/isaaclab/isaaclab/managers/observation_manager.py     │
└─────────────────────────────────────────────────────────────────────────────┘

observation_manager.compute()
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Iterate Over Observation Groups                                          │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def compute(self) -> dict[str, torch.Tensor]:                        │ │
│    │     obs_dict = {}                                                    │ │
│    │     for group_name, group in self._groups.items():                   │ │
│    │         obs_dict[group_name] = self._compute_group(group)            │ │
│    │     return obs_dict                                                  │ │
│    │                                                                       │ │
│    │ # Groups: "policy" (actor), "critic", "privileged", etc.             │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              │ Per observation group
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. Compute Observation Terms                                                │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def _compute_group(self, group) -> torch.Tensor:                     │ │
│    │     obs_list = []                                                    │ │
│    │     for term_cfg in group.terms:                                     │ │
│    │         # Call observation function                                  │ │
│    │         obs = term_cfg.func(self._env, **term_cfg.params)            │ │
│    │                                                                       │ │
│    │         # Apply modifiers if specified                               │ │
│    │         if term_cfg.modifiers:                                       │ │
│    │             for modifier in term_cfg.modifiers:                      │ │
│    │                 obs = modifier(obs)                                  │ │
│    │                                                                       │ │
│    │         # Apply noise if specified                                   │ │
│    │         if term_cfg.noise:                                           │ │
│    │             obs = term_cfg.noise.func(obs, term_cfg.noise)           │ │
│    │                                                                       │ │
│    │         obs_list.append(obs)                                         │ │
│    │                                                                       │ │
│    │     # Concatenate all terms                                          │ │
│    │     return torch.cat(obs_list, dim=-1)                               │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              │ Per observation term
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Example Observation Functions                                            │
│    File: source/isaaclab/isaaclab/envs/mdp/observations.py                  │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Joint positions                                                    │ │
│    │ def joint_pos(env, asset_cfg) -> torch.Tensor:                       │ │
│    │     asset = env.scene[asset_cfg.name]                                │ │
│    │     return asset.data.joint_pos[:, asset_cfg.joint_ids]              │ │
│    │                                                                       │ │
│    │ # Base linear velocity in body frame                                 │ │
│    │ def base_lin_vel(env, asset_cfg) -> torch.Tensor:                    │ │
│    │     asset = env.scene[asset_cfg.name]                                │ │
│    │     return asset.data.root_lin_vel_b                                 │ │
│    │                                                                       │ │
│    │ # Height scan from ray caster                                        │ │
│    │ def height_scan(env, sensor_cfg) -> torch.Tensor:                    │ │
│    │     sensor = env.scene.sensors[sensor_cfg.name]                      │ │
│    │     return sensor.data.ray_hits_w[..., 2] - env.scene.terrain.origin │ │
│    │                                                                       │ │
│    │ # Previous action                                                    │ │
│    │ def last_action(env) -> torch.Tensor:                                │ │
│    │     return env.action_manager.action                                 │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Optional: History Buffer                                                 │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ if group.enable_history:                                             │ │
│    │     # Maintain circular buffer of past observations                  │ │
│    │     self._history_buffer.append(obs)                                 │ │
│    │     # Concatenate history to current observation                     │ │
│    │     obs = torch.cat([obs, self._history_buffer.get_all()], dim=-1)   │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Return Observation Dictionary                                            │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ {                                                                    │ │
│    │     "policy": torch.Tensor[num_envs, policy_obs_dim],                │ │
│    │     "critic": torch.Tensor[num_envs, critic_obs_dim],  # Optional    │ │
│    │     ...                                                              │ │
│    │ }                                                                    │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Reset Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Environment Reset Flow                            │
│           File: source/isaaclab/isaaclab/envs/manager_based_rl_env.py       │
└─────────────────────────────────────────────────────────────────────────────┘

env.reset() or internal reset from step()
              │
              │ env_ids: indices of environments to reset
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Reset Scene Assets                                                       │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def _reset_idx(self, env_ids: Sequence[int]):                        │ │
│    │     # Reset scene entities to initial/random state                   │ │
│    │     self.scene.reset(env_ids)                                        │ │
│    │                                                                       │ │
│    │     # Internal: For each asset                                       │ │
│    │     # - Reset root state (position, orientation, velocities)         │ │
│    │     # - Reset joint state (positions, velocities)                    │ │
│    │     # - Clear actuator history                                       │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. Apply Reset Events (Domain Randomization)                                │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Apply event manager reset functions                                │ │
│    │ self.event_manager.apply(mode="reset", env_ids=env_ids)              │ │
│    │                                                                       │ │
│    │ # Example reset events:                                              │ │
│    │ # - Randomize robot initial pose                                     │ │
│    │ # - Randomize object positions                                       │ │
│    │ # - Randomize physics parameters (mass, friction)                    │ │
│    │ # - Reset terrain level (curriculum)                                 │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Reset Managers                                                           │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Reset action manager state                                         │ │
│    │ self.action_manager.reset(env_ids)                                   │ │
│    │                                                                       │ │
│    │ # Resample commands for goal-conditioned tasks                       │ │
│    │ self.command_manager.reset(env_ids)                                  │ │
│    │                                                                       │ │
│    │ # Clear observation history if enabled                               │ │
│    │ self.observation_manager.reset(env_ids)                              │ │
│    │                                                                       │ │
│    │ # Reset reward tracking                                              │ │
│    │ self.reward_manager.reset(env_ids)                                   │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Reset Episode Buffers                                                    │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Clear episode tracking                                             │ │
│    │ self.episode_length_buf[env_ids] = 0                                 │ │
│    │ self.reset_buf[env_ids] = False                                      │ │
│    │ self.reset_terminated[env_ids] = False                               │ │
│    │ self.reset_time_outs[env_ids] = False                                │ │
│    │                                                                       │ │
│    │ # Log episode statistics (optional)                                  │ │
│    │ self.extras["episode"] = {"reward": ..., "length": ...}              │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Write Reset State to Simulation                                          │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Apply the reset state to physics                                   │ │
│    │ self.scene.write_data_to_sim()                                       │ │
│    │                                                                       │ │
│    │ # Step simulation once to propagate changes                          │ │
│    │ self.sim.step(render=False)                                          │ │
│    │ self.scene.update(dt=self.physics_dt)                                │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Event Manager Reset Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       Event Manager Reset Detail                             │
│              File: source/isaaclab/isaaclab/managers/event_manager.py       │
└─────────────────────────────────────────────────────────────────────────────┘

event_manager.apply(mode="reset", env_ids=[0, 5, 10])
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ Execute Reset Event Terms                                                   │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ for term in self._reset_terms:                                       │ │
│    │     term.func(                                                       │ │
│    │         env=self._env,                                               │ │
│    │         env_ids=env_ids,                                             │ │
│    │         **term.params                                                │ │
│    │     )                                                                │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
│                                                                             │
│ Example Event Functions (source/isaaclab/isaaclab/envs/mdp/events.py):      │
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ # Randomize robot root state                                            │ │
│ │ def reset_root_state_uniform(env, env_ids, asset_cfg,                   │ │
│ │                               pose_range, velocity_range):              │ │
│ │     asset = env.scene[asset_cfg.name]                                   │ │
│ │     # Sample random poses within range                                  │ │
│ │     pos = sample_uniform(pose_range["pos"], len(env_ids))               │ │
│ │     quat = sample_uniform(pose_range["rot"], len(env_ids))              │ │
│ │     # Apply to asset                                                    │ │
│ │     asset.write_root_pose_to_sim(pos, quat, env_ids)                    │ │
│ │                                                                         │ │
│ │ # Randomize joint positions                                             │ │
│ │ def reset_joints_by_offset(env, env_ids, asset_cfg,                     │ │
│ │                             position_range, velocity_range):            │ │
│ │     asset = env.scene[asset_cfg.name]                                   │ │
│ │     # Get default + random offset                                       │ │
│ │     default_pos = asset.data.default_joint_pos[env_ids]                 │ │
│ │     offset = sample_uniform(position_range, len(env_ids))               │ │
│ │     asset.write_joint_state_to_sim(default_pos + offset, ..., env_ids)  │ │
│ │                                                                         │ │
│ │ # Randomize physics properties                                          │ │
│ │ def randomize_rigid_body_mass(env, env_ids, asset_cfg, mass_range):     │ │
│ │     asset = env.scene[asset_cfg.name]                                   │ │
│ │     masses = sample_uniform(mass_range, len(env_ids))                   │ │
│ │     asset.write_root_mass_to_sim(masses, env_ids)                       │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## RL Training Loop Integration

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        RL Training Loop Integration                          │
│                 File: source/isaaclab_rl/isaaclab_rl/                        │
└─────────────────────────────────────────────────────────────────────────────┘

RL Training Script (e.g., train.py)
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Create Environment                                                       │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Using gymnasium registry                                           │ │
│    │ env = gym.make("Isaac-Velocity-Flat-Anymal-C-v0", num_envs=4096)     │ │
│    │                                                                       │ │
│    │ # Or direct instantiation                                            │ │
│    │ env = ManagerBasedRLEnv(cfg=AnymalCFlatEnvCfg())                      │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. Wrap Environment for RL Framework                                        │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # RSL-RL wrapper                                                     │ │
│    │ from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper                    │ │
│    │ env = RslRlVecEnvWrapper(env)                                        │ │
│    │                                                                       │ │
│    │ # SKRL wrapper                                                       │ │
│    │ from isaaclab_rl.skrl import SkrlVecEnvWrapper                       │ │
│    │ env = SkrlVecEnvWrapper(env)                                         │ │
│    │                                                                       │ │
│    │ # Wrapper responsibilities:                                          │ │
│    │ # - Convert observation dict to tensor format expected by algorithm  │ │
│    │ # - Handle action scaling/clipping                                   │ │
│    │ # - Provide num_envs, obs_dim, action_dim properties                 │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Initialize RL Algorithm                                                  │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Example: RSL-RL PPO                                                │ │
│    │ from rsl_rl.algorithms import PPO                                    │ │
│    │ from rsl_rl.modules import ActorCritic                               │ │
│    │                                                                       │ │
│    │ policy = ActorCritic(                                                │ │
│    │     num_obs=env.num_obs,                                             │ │
│    │     num_actions=env.num_actions,                                     │ │
│    │     hidden_dims=[256, 256],                                          │ │
│    │ )                                                                    │ │
│    │                                                                       │ │
│    │ algorithm = PPO(                                                     │ │
│    │     actor_critic=policy,                                             │ │
│    │     num_learning_epochs=5,                                           │ │
│    │     num_mini_batches=4,                                              │ │
│    │ )                                                                    │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Training Loop                                                            │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ obs, _ = env.reset()                                                 │ │
│    │                                                                       │ │
│    │ for iteration in range(max_iterations):                              │ │
│    │     # Rollout collection                                             │ │
│    │     with torch.no_grad():                                            │ │
│    │         for step in range(num_steps_per_iteration):                  │ │
│    │             # Get action from policy                                 │ │
│    │             actions = policy.act(obs)                                │ │
│    │                                                                       │ │
│    │             # Step environment                                       │ │
│    │             next_obs, rewards, terminated, truncated, infos = (      │ │
│    │                 env.step(actions)                                    │ │
│    │             )                                                        │ │
│    │                                                                       │ │
│    │             # Store transition                                       │ │
│    │             rollout_buffer.add(obs, actions, rewards, ...)           │ │
│    │             obs = next_obs                                           │ │
│    │                                                                       │ │
│    │     # Policy update                                                  │ │
│    │     algorithm.update(rollout_buffer)                                 │ │
│    │                                                                       │ │
│    │     # Logging                                                        │ │
│    │     log_metrics(iteration, infos)                                    │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Data Flow During Training

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     Single Training Step Data Flow                           │
└─────────────────────────────────────────────────────────────────────────────┘

                    ┌─────────────────────┐
                    │     RL Policy       │
                    │  (Actor Network)    │
                    └──────────┬──────────┘
                               │
                    obs [4096, obs_dim]
                               │
                               ▼
                    ┌─────────────────────┐
                    │   policy.act(obs)   │
                    └──────────┬──────────┘
                               │
                  actions [4096, action_dim]
                               │
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                         env.step(actions)                                    │
│ ┌──────────────────────────────────────────────────────────────────────────┐ │
│ │                                                                          │ │
│ │  Actions → ActionManager → Assets → Physics → Scene.update()            │ │
│ │                                                                          │ │
│ │  Rewards ← RewardManager.compute()                                       │ │
│ │  Dones ← TerminationManager.compute()                                    │ │
│ │  Obs ← ObservationManager.compute()                                      │ │
│ │                                                                          │ │
│ └──────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
          ┌────────────────────┼────────────────────┐
          │                    │                    │
          ▼                    ▼                    ▼
    next_obs            rewards [4096]        dones [4096]
   [4096, obs_dim]                              (bool)
          │                    │                    │
          └────────────────────┼────────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Rollout Buffer    │
                    │  (Store Transition) │
                    └──────────┬──────────┘
                               │
                     After N steps
                               │
                               ▼
                    ┌─────────────────────┐
                    │  algorithm.update() │
                    │  (PPO/SAC/etc.)     │
                    └─────────────────────┘
```

---

## Asset Loading Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Asset Loading Flow                                  │
│              File: source/isaaclab/isaaclab/assets/articulation/             │
└─────────────────────────────────────────────────────────────────────────────┘

ArticulationCfg Definition
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. Configuration Parsing                                                    │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ @configclass                                                         │ │
│    │ class ArticulationCfg(AssetBaseCfg):                                 │ │
│    │     prim_path: str = "/World/Robot"                                  │ │
│    │     spawn: SpawnerCfg = UsdFileCfg(                                  │ │
│    │         usd_path="path/to/robot.usd",                                │ │
│    │         rigid_props=RigidBodyPropertiesCfg(...)                      │ │
│    │     )                                                                │ │
│    │     init_state: InitialStateCfg = InitialStateCfg(                   │ │
│    │         pos=(0, 0, 0.5),                                             │ │
│    │         joint_pos={".*": 0.0},                                       │ │
│    │     )                                                                │ │
│    │     actuators: dict = {"legs": ActuatorCfg(...)}                     │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 2. USD Spawning                                                             │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ # Called by InteractiveScene                                         │ │
│    │ def spawn_from_usd(prim_path, cfg: UsdFileCfg):                       │ │
│    │     # Load USD file to stage                                         │ │
│    │     prim = stage.DefinePrim(prim_path)                               │ │
│    │     prim.GetReferences().AddReference(cfg.usd_path)                  │ │
│    │                                                                       │ │
│    │     # Apply physics schemas                                          │ │
│    │     apply_articulation_root_properties(prim, cfg.articulation_props) │ │
│    │     apply_rigid_body_properties(prim, cfg.rigid_props)               │ │
│    │     apply_collision_properties(prim, cfg.collision_props)            │ │
│    │                                                                       │ │
│    │     return prim                                                      │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 3. Asset Object Creation                                                    │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ class Articulation(AssetBase):                                       │ │
│    │     def __init__(self, cfg: ArticulationCfg):                        │ │
│    │         # Store configuration                                        │ │
│    │         self.cfg = cfg                                               │ │
│    │                                                                       │ │
│    │         # Create data container                                      │ │
│    │         self._data = ArticulationData()                              │ │
│    │                                                                       │ │
│    │         # Parse joint/body names from USD                            │ │
│    │         self._parse_prim_info()                                      │ │
│    │                                                                       │ │
│    │         # Setup actuators                                            │ │
│    │         for name, act_cfg in cfg.actuators.items():                  │ │
│    │             self._actuators[name] = act_cfg.class_type(act_cfg, ...)│ │
│    │                                                                       │ │
│    │         # Register callback for physics handle creation              │ │
│    │         self._register_sim_callbacks()                               │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              │ sim.play() triggers callback
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 4. Physics Handle Initialization                                            │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def _initialize_impl(self):                                          │ │
│    │     """Called when simulation starts playing."""                     │ │
│    │                                                                       │ │
│    │     # Create ArticulationView for GPU tensor access                  │ │
│    │     from omni.isaac.core.articulations import ArticulationView       │ │
│    │     self._view = ArticulationView(                                   │ │
│    │         prim_paths_expr=self._prim_path_pattern,                     │ │
│    │         name=self.cfg.prim_path,                                     │ │
│    │     )                                                                │ │
│    │     self._view.initialize()                                          │ │
│    │                                                                       │ │
│    │     # Allocate data buffers                                          │ │
│    │     self._data.joint_pos = torch.zeros(                              │ │
│    │         (self.num_instances, self.num_joints), device=self.device    │ │
│    │     )                                                                │ │
│    │     # ... similar for joint_vel, joint_acc, root_state, etc.         │ │
│    │                                                                       │ │
│    │     # Initialize actuators                                           │ │
│    │     for actuator in self._actuators.values():                        │ │
│    │         actuator.initialize(joint_ids, joint_limits, ...)            │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 5. Runtime: Data Buffer Updates                                             │
│    ┌──────────────────────────────────────────────────────────────────────┐ │
│    │ def update(self, dt: float):                                         │ │
│    │     """Called every simulation step to read from physics."""         │ │
│    │                                                                       │ │
│    │     # Read joint state from physics tensors                          │ │
│    │     self._data.joint_pos[:] = self._view.get_joint_positions()       │ │
│    │     self._data.joint_vel[:] = self._view.get_joint_velocities()      │ │
│    │                                                                       │ │
│    │     # Read body state                                                │ │
│    │     self._data.body_pos_w[:] = self._view.get_body_transforms()      │ │
│    │                                                                       │ │
│    │     # Compute derived quantities                                     │ │
│    │     self._data.root_lin_vel_b = quat_rotate_inverse(                 │ │
│    │         self._data.root_quat_w, self._data.root_lin_vel_w            │ │
│    │     )                                                                │ │
│    └──────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Sensor Update Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          Sensor Update Flow                                  │
│               File: source/isaaclab/isaaclab/sensors/                        │
└─────────────────────────────────────────────────────────────────────────────┘

scene.update(dt) calls sensor.update(dt)
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Camera Sensor Update                                 │
│              File: source/isaaclab/isaaclab/sensors/camera/camera.py        │
└─────────────────────────────────────────────────────────────────────────────┘
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ class Camera(SensorBase):                                               │ │
│ │     def update(self, dt: float):                                        │ │
│ │         # Check if update is needed (based on update_period)            │ │
│ │         if self._should_update():                                       │ │
│ │             # Request render from Isaac Sim                             │ │
│ │             for annotator in self._annotators:                          │ │
│ │                 # Get data from render product                          │ │
│ │                 data = annotator.get_data()                             │ │
│ │                                                                         │ │
│ │             # Process and store                                         │ │
│ │             self._data.rgb = self._process_rgb(data["rgb"])             │ │
│ │             self._data.depth = self._process_depth(data["depth"])       │ │
│ │             self._data.semantic = data.get("semantic_segmentation")     │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                       Contact Sensor Update                                  │
│         File: source/isaaclab/isaaclab/sensors/contact_sensor/               │
└─────────────────────────────────────────────────────────────────────────────┘
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ class ContactSensor(SensorBase):                                        │ │
│ │     def update(self, dt: float):                                        │ │
│ │         # Read from physics contact report                              │ │
│ │         contact_data = self._contact_view.get_net_contact_forces()      │ │
│ │                                                                         │ │
│ │         # Store in data buffer                                          │ │
│ │         self._data.net_forces_w[:] = contact_data                       │ │
│ │                                                                         │ │
│ │         # Compute additional metrics                                    │ │
│ │         self._data.force_magnitude = torch.norm(contact_data, dim=-1)   │ │
│ │         self._data.is_in_contact = self._data.force_magnitude > 0.1     │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                        Ray Caster Update                                     │
│          File: source/isaaclab/isaaclab/sensors/ray_caster/                  │
└─────────────────────────────────────────────────────────────────────────────┘
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ class RayCaster(SensorBase):                                            │ │
│ │     def update(self, dt: float):                                        │ │
│ │         # Get current sensor pose                                       │ │
│ │         pos, quat = self._get_sensor_frame()                            │ │
│ │                                                                         │ │
│ │         # Transform ray directions to world frame                       │ │
│ │         ray_starts = pos.unsqueeze(1) + self._ray_offset                │ │
│ │         ray_dirs = quat_apply(quat.unsqueeze(1), self._ray_directions)  │ │
│ │                                                                         │ │
│ │         # Cast rays using NVIDIA Warp                                   │ │
│ │         hits = wp.raycast(                                              │ │
│ │             self._mesh_id,                                              │ │
│ │             ray_starts.flatten(),                                       │ │
│ │             ray_dirs.flatten(),                                         │ │
│ │             max_dist=self.cfg.max_distance,                             │ │
│ │         )                                                               │ │
│ │                                                                         │ │
│ │         # Store results                                                 │ │
│ │         self._data.ray_hits_w[:] = hits.reshape(num_envs, num_rays, 3)  │ │
│ │         self._data.ray_distances[:] = torch.norm(                       │ │
│ │             hits - ray_starts, dim=-1                                   │ │
│ │         )                                                               │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         IMU Sensor Update                                    │
│               File: source/isaaclab/isaaclab/sensors/imu/                    │
└─────────────────────────────────────────────────────────────────────────────┘
│ ┌─────────────────────────────────────────────────────────────────────────┐ │
│ │ class Imu(SensorBase):                                                  │ │
│ │     def update(self, dt: float):                                        │ │
│ │         # Read from physics rigid body view                             │ │
│ │         lin_acc = self._body_view.get_linear_accelerations()            │ │
│ │         ang_vel = self._body_view.get_angular_velocities()              │ │
│ │                                                                         │ │
│ │         # Transform to sensor frame                                     │ │
│ │         self._data.lin_acc_b = quat_rotate_inverse(                     │ │
│ │             self._data.quat_w, lin_acc                                  │ │
│ │         )                                                               │ │
│ │         self._data.ang_vel_b = quat_rotate_inverse(                     │ │
│ │             self._data.quat_w, ang_vel                                  │ │
│ │         )                                                               │ │
│ │                                                                         │ │
│ │         # Add gravity component                                         │ │
│ │         self._data.lin_acc_b += quat_rotate_inverse(                    │ │
│ │             self._data.quat_w, torch.tensor([0, 0, 9.81])               │ │
│ │         )                                                               │ │
│ └─────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Summary

This code flow documentation covers the key execution paths in Isaac Lab:

1. **Application Startup** - AppLauncher → SimulationContext → Module imports
2. **Environment Creation** - Config validation → Scene creation → Manager initialization
3. **Simulation Loop** - Action processing → Physics stepping → Reward/observation computation
4. **Reset Handling** - Scene reset → Event randomization → Buffer clearing
5. **RL Integration** - Environment wrapping → Rollout collection → Policy updates
6. **Asset Management** - USD spawning → Physics handle creation → Runtime updates
7. **Sensor Pipeline** - Per-sensor update logic → Data buffering

The modular design allows for flexible composition of environments while maintaining efficient GPU-accelerated execution across thousands of parallel instances.
