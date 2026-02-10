# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import CurriculumTermCfg
from pathlib import Path
from . import mdp

##
# Pre-defined configs
##

CONFIG_DIR = Path(__file__).resolve().parent # current dir

CARTPOLE_ROOT = CONFIG_DIR.parent.parent.parent.parent.parent.parent.parent.parent # nav to parent directory

USD_PATH = CARTPOLE_ROOT/ "sim_usd" / "triple_pendulum.usd" #usd path

## Triple ouble cartpole
CART_TRIPLE_PENDULUM_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(USD_PATH),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=100.0,
            enable_gyroscopic_forces=True,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
            sleep_threshold=0.005,
            stabilization_threshold=0.001,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 2.0), joint_pos={"rail_to_cart": 0.0, "cart_to_pole": 0.0, "pole_to_pole": 0.0, "pole_to_pole2": 0.0}
    ),
    actuators={
        "cart_actuator": ImplicitActuatorCfg(
            joint_names_expr=["rail_to_cart"],
            effort_limit=400.0,
            velocity_limit=100.0,
            stiffness=0.0,
            damping=20.0, # increased damping from 10>20, reduce wiggling/oscilation
        ),
        "pole_actuator": ImplicitActuatorCfg(
            joint_names_expr=["cart_to_pole"], effort_limit=400.0, velocity_limit=100.0, stiffness=0.0, damping=0.0
        ),
        "pole2_actuator": ImplicitActuatorCfg(
            joint_names_expr=["pole_to_pole"], effort_limit=400.0, velocity_limit=100.0, stiffness=0.0, damping=0.0
        ),
        "pendulum_actuator": ImplicitActuatorCfg(
            joint_names_expr=["pole_to_pole2"], effort_limit=400.0, velocity_limit=100.0, stiffness=0.0, damping=0.0
        ),
    },
)


##
# Scene definition
##


@configclass
class CartpoleTripleSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # robot
    robot: ArticulationCfg = CART_TRIPLE_PENDULUM_CFG.replace(prim_path="{ENV_REGEX_NS}/triple_cartpole")

    # lights
    distant_light = AssetBaseCfg(
        prim_path="/Environment/defaultLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


##
# MDP settings
##


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_effort = mdp.JointEffortActionCfg(asset_name="robot", joint_names=["rail_to_cart"], scale=100.0)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # reset
    reset_cart_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["rail_to_cart"]),
            "position_range": (-1.0, 1.0),
            "velocity_range": (-0.5, 0.5),
        },
    )

    reset_pole_position = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]),
            "position_range": (-0.05 * math.pi, 0.05 * math.pi),
            "velocity_range": (-0.05 * math.pi, 0.05 * math.pi),
        },
    )

    reset_pole_position_double = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["pole_to_pole"]),
            "position_range": (-0.05 * math.pi, 0.05 * math.pi), # Initially trained at +/- 9 degrees, increased to +/- 45 degrees
            "velocity_range": (-0.05 * math.pi, 0.05 * math.pi), # This allowed for cirriculum based learning
        },                                                       # Additionally, increased pos/vel range allowed for more aggressive distubance when simulating the agent in action.
    )

    reset_pole_position_triple = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=["pole_to_pole2"]),
            "position_range": (-0.05 * math.pi, 0.05 * math.pi), # Initially trained at +/- 9 degrees, increased to +/- 45 degrees
            "velocity_range": (-0.05 * math.pi, 0.05 * math.pi), # This allowed for cirriculum based learning
        },                                                       # Additionally, increased pos/vel range allowed for more aggressive distubance when simulating the agent in action.
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Removed alive and termination rewards.
    # # (1) Constant running reward
    # alive = RewTerm(func=mdp.is_alive, weight=1.0)
    # # (2) Failure penalty
    # terminating = RewTerm(func=mdp.is_terminated, weight=-2.0)

    # (1) Primary task: keep poles upright
    pole_pos = RewTerm(
        func=mdp.joint_pos_target_l2_exp,
        weight=20.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"]), 
                "target": 0.0,
                "sigma": 0.1},
    )

    pole_pos_double = RewTerm(
        func=mdp.joint_pos_abs_target_exp,
        weight=5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole", "pole_to_pole"]), 
                "target": 0.0,
                "sigma":0.6
                },
    )

    pole_pos_triple = RewTerm(
        func=mdp.joint_pos_abs_target_exp,
        weight=5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole", "pole_to_pole", "pole_to_pole2"]), 
                "target": 0.0,
                "sigma":0.6
                },
    )

    # (2) Shaping tasks: center cart
    cart_pos = RewTerm(
        func=mdp.joint_pos_target_l2,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["rail_to_cart"]), 
                "target": 0.0},
    )

    # (3) Shaping tasks: lower cart velocity
    cart_vel = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["rail_to_cart"])},
    )
    # (4) Shaping tasks: lower poles angular velocity
    pole_vel = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["cart_to_pole"])},
    )
    pole_vel_double = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["pole_to_pole"])}
)
    
    pole_vel_triple = RewTerm(
        func=mdp.joint_vel_l1,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["pole_to_pole2"])}
)
    

@configclass
class CirriculumCfg:

    # Phase 1 -> Phase 2:
    # Reduce emphasis on pole 1 and increase emphasis on chain(poles 2/3)
    reduce_pole_pos_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "pole_pos",
            "weight": 10.0,  # Reduce from 20.0 to 10.0
            "num_steps": 6_000,
        }
    )
    
    increase_double_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "pole_pos_double",
            "weight": 8.0,  # Increase from 5.0 to 8.0
            "num_steps": 6_000,
        }
    )
    
    increase_triple_weight = CurriculumTermCfg(
        func=mdp.modify_reward_weight,
        params={
            "term_name": "pole_pos_triple",
            "weight": 8.0,  # Increase from 5.0 to 8.0
            "num_steps": 6_000,
        }
    )




@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # Removed, cart can't terminate due to out of bounds, physics limitation of simulator
    # # (2) Cart out of bounds
    # cart_out_of_bounds = DoneTerm(
    #     func=mdp.joint_pos_out_of_manual_limit,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]), "bounds": (-3.0, 3.0)},
    # )


##
# Environment configuration
##


@configclass
class CartpoleTripleEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: CartpoleTripleSceneCfg = CartpoleTripleSceneCfg(num_envs=4096, env_spacing=6.0)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    cirriculum: CirriculumCfg = CirriculumCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 15
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation