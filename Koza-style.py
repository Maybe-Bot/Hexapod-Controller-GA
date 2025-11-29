"""
gp_hexapod.py

Koza-style tree GP controller for a 12-servo hexapod.

- ONE tree per individual (not 12).
- At each timestep we evaluate the SAME tree 12 times,
  passing a different joint_index each time.
- The tree sees joint_index implicitly: terminals like 'q' and 'dq'
  look up q[joint_index] and dq[joint_index].

This file is a SKELETON:
- You must wire in your own PyBullet hexapod (URDF path, joint indices, etc.).
- All "things you might tune" live in the CONFIG section below.
"""

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import List, Callable, Optional, Tuple
from pathlib import Path
import json

# If you are not yet using PyBullet, you can comment this out.
import pybullet as p
import pybullet_data

# ============================================================
# CONFIG: PUT ALL TUNABLE PARAMETERS HERE
# ============================================================

# General
NUM_JOINTS = 12
POP_SIZE = 222
FIRST_GEN_POP_SIZE = 777  # set higher if you want an oversized initial generation
NUM_GENERATIONS = 200
NUM_WORKERS = 4  # process pool size; set to your machine's core count
START_BASE_HEIGHT = 0.08  # initial z height for the base when loading the URDF
RUN_OUTPUT_DIR = Path("runs")  # where to store final top performers

# Tree shape
MAX_TREE_DEPTH = 5          # hard limit on how deep trees may grow
MAX_NODES_PER_TREE = 64     # hard limit on how many nodes per tree

# Selection
TOURNAMENT_SIZE = 40         # size of the small contest used to pick parents
ELITE_FRACTION = 0.01       # top 2% are "elites"
ELITE_MAX_AGE = 7           # each elite can be carried unchanged at most 4 gens

# Reproduction mix
SEXUAL_FRACTION = 0.7       # fraction of offspring created via crossover
# Of the SEXUAL offspring:
SEXUAL_MUTATED_CHILD_FRACTION = 0.2  # 20% of sexual children get extra mutation
# Remaining offspring are created via mutation of a single parent
MUTATION_ONLY_FRACTION = 1.0 - SEXUAL_FRACTION

# Mutation
POINT_MUTATION_PROB = 0.05  # chance per node to change primitive/terminal
SUBTREE_MUTATION_PROB = 0.10  # chance per tree to do big subtree mutation

# Episode timing (depends on generation index)
DT = 4.0 / 240.0

# (start_gen, end_gen_exclusive, episode_length_seconds)
EPISODE_SCHEDULE = [
    (0, 10, 9.0),      # gens 0-9: 1 second episodes
    (10, 50, 4.0),     # gens 10-49: 2 sec
    (50, 10**9, 4.0),  # gens 50+: 4 sec
]

# Reward: move to a random goal point on the ground plane
GOAL_BASE_DISTANCE = 0.01    # starting goal distance
GOAL_DISTANCE_INCREMENT = 0.005  # added per goal reached
GOAL_RADIUS = 0.005        #  if within this radius, consider "reached"
GOAL_BONUS = 1          # /10 extra bonus for ending inside GOAL_RADIUS

# Parsimony (tree size penalty). Start with 0.0, increase later if trees bloat.
PARSIMONY_COEFF = 0.0  # fitness -= PARSIMONY_COEFF * node_count

# Servo / joint safety
INTERNAL_CLAMP = 1e3   # clamp intermediate float values to [-INTERNAL_CLAMP, +INTERNAL_CLAMP]
DIV_EPS = 1e-6         # avoid division by very small numbers
# MG90S-ish servo limits (approximate)
SERVO_MAX_TORQUE = 0.18  # Nm, ~1.8 kg*cm at 1 cm
SERVO_MAX_VELOCITY = math.radians(60) / 0.1  # ~10.47 rad/s (0.1s per 60deg)
SERVO_POSITION_GAIN = 1.0
SERVO_VELOCITY_GAIN = 0.2

# Joint limits for mapping outputs to servo angles (radians).
# You MUST fill these with the correct limits for your hexapod.
# Example: JOINT_LIMITS[j] = (lower_angle, upper_angle)
HIP_LIMIT = math.radians(45)    # +/-45 degrees
KNEE_LIMIT = math.radians(90)   # +/-90 degrees
JOINT_LIMITS = [
    (-HIP_LIMIT, HIP_LIMIT), (-KNEE_LIMIT, KNEE_LIMIT),  # leg0
    (-HIP_LIMIT, HIP_LIMIT), (-KNEE_LIMIT, KNEE_LIMIT),  # leg1
    (-HIP_LIMIT, HIP_LIMIT), (-KNEE_LIMIT, KNEE_LIMIT),  # leg2
    (-HIP_LIMIT, HIP_LIMIT), (-KNEE_LIMIT, KNEE_LIMIT),  # leg3
    (-HIP_LIMIT, HIP_LIMIT), (-KNEE_LIMIT, KNEE_LIMIT),  # leg4
    (-HIP_LIMIT, HIP_LIMIT), (-KNEE_LIMIT, KNEE_LIMIT),  # leg5
]

# Phase offsets for each joint, if you want them (can be all zeros to start)
JOINT_PHASES = [0.0 for _ in range(NUM_JOINTS)]
KNEE_NEUTRAL = -math.radians(32)  # start knees pitched down a bit for clearance

# GUI debugging !!!!!!!!!!!!!!!HEADLESS!!!!!!!!!!!!!!!!!!!!!!!!!!!
USE_GUI_FOR_BEST_EVERY_N_GENS = 0  # 0 to disable; e.g. 10 = visualize best every 10 generations
GUI_PLAYBACK_SPEED = 0.5  # 1.0 = real-time-ish; <1 slows down, >1 speeds up

# Random seeds (optional)
RANDOM_SEED = 12345

# URDF and joint definitions
URDF_PATH = "hexapod.urdf"
JOINT_NAME_ORDER = [
    "leg0_hip_yaw", "leg0_knee_pitch",
    "leg1_hip_yaw", "leg1_knee_pitch",
    "leg2_hip_yaw", "leg2_knee_pitch",
    "leg3_hip_yaw", "leg3_knee_pitch",
    "leg4_hip_yaw", "leg4_knee_pitch",
    "leg5_hip_yaw", "leg5_knee_pitch",
]

# ============================================================
# GP PRIMITIVES AND TERMINALS
# ============================================================

def clamp(x: float) -> float:
    """Keep internal values within a safe numeric range."""
    if x > INTERNAL_CLAMP:
        return INTERNAL_CLAMP
    if x < -INTERNAL_CLAMP:
        return -INTERNAL_CLAMP
    return x

def p_add(x, y): return clamp(x + y)
def p_sub(x, y): return clamp(x - y)
def p_mul(x, y): return clamp(x * y)
def p_div(x, y):
    """Protected division: avoid division by 0."""
    if abs(y) < DIV_EPS:
        return 0.0
    return clamp(x / y)

def p_sin(x):  return math.sin(clamp(x))
def p_tanh(x): return math.tanh(clamp(x))

def p_if_gt(a, b, c, d): return c if a > b else d
def p_if_lt(a, b, c, d): return c if a < b else d

# Function set: name -> (callable, arity)
FUNCTION_SET = {
    "add": (p_add, 2),
    "sub": (p_sub, 2),
    "mul": (p_mul, 2),
    "div": (p_div, 2),
    "sin": (p_sin, 1),
    "tanh": (p_tanh, 1),
    "if_gt": (p_if_gt, 4),
    "if_lt": (p_if_lt, 4),
}

FUNCTION_NAMES = list(FUNCTION_SET.keys())

# Terminal types:
#   'q'         -> q[joint_index] (current angle for that joint)
#   'dq'        -> dq[joint_index] (current velocity)
#   'time'      -> time t
#   'phase'     -> JOINT_PHASES[joint_index]
#   'const'     -> numeric constant
#   'goal_dx'   -> current goal offset x (goal_x - base_x)
#   'goal_dy'   -> current goal offset y (goal_y - base_y)
#   'goal_dist' -> current distance to goal
TERMINAL_KINDS = ["q", "dq", "time", "phase", "const", "goal_dx", "goal_dy", "goal_dist"]

def random_const() -> float:
    """Random constant for terminals, safe range."""
    return random.uniform(-2.0, 2.0)

# ============================================================
# TREE, INDIVIDUAL, CONTEXT
# ============================================================

@dataclass
class Node:
    """
    One tree node.

    - If terminal_info is not None, this is a leaf (terminal).
    - Otherwise, func_name identifies a primitive in FUNCTION_SET,
      and 'children' is a list of child Nodes.
    """
    func_name: Optional[str] = None
    children: List["Node"] = field(default_factory=list)
    terminal_info: Optional[tuple] = None  # e.g. ('q', None) or ('const', 1.23)

    def is_terminal(self) -> bool:
        return self.terminal_info is not None


@dataclass
class Individual:
    """
    One GP program controlling the whole robot.

    - 'root' is the root Node of the single tree.
    - 'fitness' is the result of evaluation (higher is better).
    - 'age_as_elite' is how many generations this individual has been carried unchanged as elite.
    """
    root: Node
    fitness: float = 0.0
    age_as_elite: int = 0


@dataclass
class Context:
    """
    Information the tree can "see" at each timestep.

    - q: list of joint angles (length NUM_JOINTS).
    - dq: list of joint velocities (length NUM_JOINTS).
    - t: current time in seconds.
    - goal_dx, goal_dy: current vector from base to goal in world frame.
    - goal_dist: distance to goal.
    """
    q: List[float]
    dq: List[float]
    t: float
    goal_dx: float
    goal_dy: float
    goal_dist: float


# ============================================================
# TREE EVALUATION
# ============================================================

def eval_node(node: Node, ctx: Context, joint_index: int) -> float:
    """
    Recursively evaluate a tree node for a given joint_index.

    The SAME tree is used for all joints; joint_index tells terminals
    which element of q and dq they should read.
    """
    if node.is_terminal():
        kind, value = node.terminal_info
        if kind == "q":
            return ctx.q[joint_index]
        elif kind == "dq":
            return ctx.dq[joint_index]
        elif kind == "time":
            return ctx.t
        elif kind == "phase":
            return JOINT_PHASES[joint_index]
        elif kind == "const":
            return value
        elif kind == "goal_dx":
            return ctx.goal_dx
        elif kind == "goal_dy":
            return ctx.goal_dy
        elif kind == "goal_dist":
            return ctx.goal_dist
        else:
            raise ValueError(f"Unknown terminal kind: {kind}")

    # Function node: evaluate all children, then apply primitive
    func, arity = FUNCTION_SET[node.func_name]
    args = [eval_node(child, ctx, joint_index) for child in node.children]
    return func(*args)


def tree_node_count(node: Node) -> int:
    """Count how many nodes are in this tree (for parsimony penalties, bloat control)."""
    if node.is_terminal():
        return 1
    return 1 + sum(tree_node_count(c) for c in node.children)


def tree_depth(node: Node) -> int:
    """Compute depth of tree: terminals have depth 1."""
    if node.is_terminal():
        return 1
    return 1 + max(tree_depth(c) for c in node.children)


# ============================================================
# RANDOM TREE GENERATION (for init and subtree mutation)
# ============================================================

def random_terminal() -> Node:
    """Create a random terminal node."""
    kind = random.choice(TERMINAL_KINDS)
    if kind == "const":
        value = random_const()
    else:
        value = None
    return Node(func_name=None, children=[], terminal_info=(kind, value))


def random_function() -> str:
    """Pick a random function name."""
    return random.choice(FUNCTION_NAMES)


def grow_tree(max_depth: int) -> Node:
    """
    "Grow" method: terminals allowed at any depth.
    This tends to create trees of mixed shape.
    """
    if max_depth == 1:
        return random_terminal()

    # Decide terminal vs function
    if random.random() < 0.5:
        return random_terminal()
    # function node
    fname = random_function()
    func, arity = FUNCTION_SET[fname]
    children = [grow_tree(max_depth - 1) for _ in range(arity)]
    return Node(func_name=fname, children=children, terminal_info=None)


def full_tree(max_depth: int) -> Node:
    """
    "Full" method: internal nodes until depth==1, then terminals.
    """
    if max_depth == 1:
        return random_terminal()
    fname = random_function()
    func, arity = FUNCTION_SET[fname]
    children = [full_tree(max_depth - 1) for _ in range(arity)]
    return Node(func_name=fname, children=children, terminal_info=None)


def random_tree_ramped(min_depth: int, max_depth: int) -> Node:
    """
    Ramped half-and-half initialization: sometimes 'full', sometimes 'grow'.
    """
    depth = random.randint(min_depth, max_depth)
    if random.random() < 0.5:
        root = grow_tree(depth)
    else:
        root = full_tree(depth)
    # If it accidentally got too big or deep, we could trim or re-generate;
    # for simplicity just accept here and rely on small depths.
    return root


# ============================================================
# SERVO OUTPUT MAPPING
# ============================================================

def map_raw_to_joint_angle(raw: float, joint_index: int) -> float:
    """
    Convert raw tree output into a safe joint angle, respecting limits.

    Steps:
    1) Squash raw with tanh into [-1, 1].
    2) Linearly map [-1, 1] into [lower_limit, upper_limit].
    """
    x = math.tanh(raw)  # safe in [-1, 1]
    lo, hi = JOINT_LIMITS[joint_index]
    center = 0.5 * (lo + hi)
    half_span = 0.5 * (hi - lo)
    return center + half_span * x


# ============================================================
# POPULATION INITIALIZATION
# ============================================================

def init_population(size: int = POP_SIZE) -> List[Individual]:
    """
    Create the initial population of individuals, each with one random tree.
    """
    pop = []
    for _ in range(size):
        root = random_tree_ramped(2, MAX_TREE_DEPTH)
        indiv = Individual(root=root)
        pop.append(indiv)
    return pop


# ============================================================
# SELECTION: TOURNAMENT THAT IGNORES ZERO-FITNESS IF POSSIBLE
# ============================================================

def tournament_select(pop: List[Individual]) -> Individual:
    """
    Tournament selection:

    - Prefer individuals with fitness > 0:
      * sample only from those if any exist.
    - If all fitness values are 0 (early gens), sample from entire pop.
    """
    positive = [ind for ind in pop if ind.fitness > 0.0]
    source = positive if positive else pop

    contestants = random.sample(source, k=min(TOURNAMENT_SIZE, len(source)))
    best = max(contestants, key=lambda ind: ind.fitness)
    return best


# ============================================================
# CROSSOVER AND MUTATION
# ============================================================

def collect_nodes_with_parents(node: Node, parent: Optional[Node] = None, out=None):
    """
    Collect all nodes with references to their parents.
    Returns list of (node, parent).
    """
    if out is None:
        out = []
    out.append((node, parent))
    if not node.is_terminal():
        for child in node.children:
            collect_nodes_with_parents(child, node, out)
    return out


def random_subtree(node: Node):
    """
    Pick a random subtree and also return its parent and index in parent.children.

    For the root, parent is None and index is None.
    """
    nodes = collect_nodes_with_parents(node)
    chosen, parent = random.choice(nodes)
    if parent is None:
        return chosen, None, None
    idx = parent.children.index(chosen)
    return chosen, parent, idx


def copy_tree(node: Node) -> Node:
    """Deep copy a tree."""
    if node.is_terminal():
        return Node(func_name=None,
                    children=[],
                    terminal_info=node.terminal_info)
    return Node(func_name=node.func_name,
                children=[copy_tree(c) for c in node.children],
                terminal_info=None)


def crossover(parent1: Individual, parent2: Individual) -> Individual:
    """
    Subtree crossover between two parents, produces ONE child.

    1) Copy both trees.
    2) Pick a random subtree in each.
    3) Swap subtrees.
    4) Enforce depth and size limits (simple retry policy).
    """
    for _attempt in range(5):  # try up to 5 times to get a valid child
        t1 = copy_tree(parent1.root)
        t2 = copy_tree(parent2.root)

        subtree1, parent_of_1, idx1 = random_subtree(t1)
        subtree2, parent_of_2, idx2 = random_subtree(t2)

        # Swap
        if parent_of_1 is None:
            new_root = copy_tree(subtree2)
        else:
            parent_of_1.children[idx1] = copy_tree(subtree2)
            new_root = t1

        # Check constraints
        if tree_depth(new_root) <= MAX_TREE_DEPTH and \
           tree_node_count(new_root) <= MAX_NODES_PER_TREE:
            return Individual(root=new_root)

    # If all attempts fail, just clone parent1
    return Individual(root=copy_tree(parent1.root))


def mutate_point(node: Node):
    """
    Point mutation: change primitive or terminal randomly.
    This mutates the tree IN PLACE.
    """
    if random.random() < POINT_MUTATION_PROB:
        if node.is_terminal():
            kind, value = node.terminal_info
            # Switch terminal kind or tweak constant
            if kind == "const":
                # small change to constant
                value += random.uniform(-0.5, 0.5)
                node.terminal_info = (kind, value)
            else:
                # change to another terminal kind
                new_kind = random.choice(TERMINAL_KINDS)
                if new_kind == "const":
                    new_val = random_const()
                else:
                    new_val = None
                node.terminal_info = (new_kind, new_val)
        else:
            # Change primitive to another with same arity (for safety you could enforce arity)
            current_arity = len(node.children)
            same_arity_funcs = [name for name, (f, ar) in FUNCTION_SET.items() if ar == current_arity]
            if same_arity_funcs:
                node.func_name = random.choice(same_arity_funcs)

    if not node.is_terminal():
        for child in node.children:
            mutate_point(child)


def mutate_subtree(root: Node) -> Node:
    """
    Subtree mutation: replace a randomly chosen subtree with a fresh random one.
    Returns a NEW root tree.
    """
    root_copy = copy_tree(root)
    target, parent, idx = random_subtree(root_copy)
    new_subtree = random_tree_ramped(2, MAX_TREE_DEPTH)
    if parent is None:
        root_copy = new_subtree
    else:
        parent.children[idx] = new_subtree

    if tree_depth(root_copy) > MAX_TREE_DEPTH or \
       tree_node_count(root_copy) > MAX_NODES_PER_TREE:
        # If invalid, fallback to original root_copy without mutation.
        # (You could also retry here.)
        return copy_tree(root)
    return root_copy


def mutate_individual(indiv: Individual) -> Individual:
    """
    Apply mutation (point and/or subtree) to an individual.
    Returns a NEW individual.
    """
    new_root = copy_tree(indiv.root)

    # Big subtree mutation with some probability
    if random.random() < SUBTREE_MUTATION_PROB:
        new_root = mutate_subtree(new_root)

    # Point mutation (small tweaks) applied to the entire tree
    mutate_point(new_root)

    return Individual(root=new_root)


# ============================================================
# EPISODE LENGTH SCHEDULE
# ============================================================

def episode_length_for_generation(gen_index: int) -> float:
    """Look up the episode length based on generation index."""
    for start_gen, end_gen, length in EPISODE_SCHEDULE:
        if start_gen <= gen_index < end_gen:
            return length
    # Fallback
    return EPISODE_SCHEDULE[-1][2]


# ============================================================
# GOAL POINT (RANDOM PER GENERATION, PROGRESSIVELY FARTHER)
# ============================================================

def sample_goal_offset(goal_index: int, rng: random.Random = random) -> (float, float):
    """
    Sample a random goal offset (dx, dy) relative to the current position.

    Distance grows with goal_index:
      dist = GOAL_BASE_DISTANCE + GOAL_DISTANCE_INCREMENT * goal_index
    Direction random in [0, 2π).
    """
    dist = GOAL_BASE_DISTANCE + GOAL_DISTANCE_INCREMENT * goal_index
    theta = rng.uniform(0, 2 * math.pi)
    dx = dist * math.cos(theta)
    dy = dist * math.sin(theta)
    return dx, dy


# ============================================================
# PYBULLET-INTEGRATION STUBS (YOU MUST IMPLEMENT)
# ============================================================

def load_hexapod_and_plane(client_mode):
    """
    Create a fresh PyBullet simulation with ground and hexapod.

    You MUST fill in correct URDF paths, base pose, etc.

    Returns:
        client_id: PyBullet client id
        hex_id: robot id
        start_base_xy: (x0, y0) start position of robot body
    """
    client_id = p.connect(client_mode)
    p.resetSimulation()
    p.setGravity(0, 0, -9.81)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())  # find plane.urdf and other built-ins

    plane_id = p.loadURDF("plane.urdf")
    hex_id = p.loadURDF(URDF_PATH, [0, 0, START_BASE_HEIGHT])

    # Set a neutral knee bend so feet are below the body at start.
    for j, name in enumerate(JOINT_NAME_ORDER):
        neutral = 0.0 if "hip" in name else KNEE_NEUTRAL
        p.resetJointState(hex_id, j, neutral)
        p.setJointMotorControl2(
            bodyUniqueId=hex_id,
            jointIndex=j,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=0,
            force=0
        )

    # TODO: read base position properly (x, y, z)
    x0, y0, z0 = p.getBasePositionAndOrientation(hex_id)[0]
    if client_mode == p.GUI:
        p.resetDebugVisualizerCamera(
            cameraDistance=0.72,  # slightly farther for ~20% more area
            cameraYaw=45,
            cameraPitch=-35,
            cameraTargetPosition=[x0, y0, z0]
        )
    return client_id, hex_id, (x0, y0)


def get_joint_states(hex_id) -> (List[float], List[float]):
    """
    Read joint angles and velocities from PyBullet for NUM_JOINTS.

    You MUST map joint indices correctly.
    """
    q, dq = [], []
    for j in range(len(JOINT_NAME_ORDER)):
        js = p.getJointState(hex_id, j)
        q.append(js[0])   # position
        dq.append(js[1])  # velocity
    return q, dq


def apply_joint_targets(hex_id, target_angles: List[float]):
    """
    Send target angles to joints. You can use position control, velocity control, etc.

    Here we use simple position control with some default gains.
    """
    for j, angle in enumerate(target_angles):
        p.setJointMotorControl2(
            bodyUniqueId=hex_id,
            jointIndex=j,
            controlMode=p.POSITION_CONTROL,
            targetPosition=angle,
            force=SERVO_MAX_TORQUE,
            positionGain=SERVO_POSITION_GAIN,
            velocityGain=SERVO_VELOCITY_GAIN,
            maxVelocity=SERVO_MAX_VELOCITY
        )


def get_base_xy(hex_id) -> (float, float):
    """Return current (x, y) position of robot body."""
    x, y, z = p.getBasePositionAndOrientation(hex_id)[0]
    return x, y


# ============================================================
# EPISODE EVALUATION (REWARD = MOVE TOWARD GOAL)
# ============================================================

def run_episode(indiv: Individual,
                episode_length: float,
                goal_seed: int,
                use_gui: bool = False) -> float:
    """
    Run a single simulation episode for one individual and return fitness.

    - reward per step = (distance_to_goal_at_prev_step - distance_to_goal_now)
      i.e. how much closer we moved.
    - extra GOAL_BONUS if we end within GOAL_RADIUS.
    """
    rng = random.Random(goal_seed)
    client_mode = p.GUI if use_gui else p.DIRECT
    client_id, hex_id, (x0, y0) = load_hexapod_and_plane(client_mode)

    # First goal (relative to current position)
    goal_count = 0
    bx, by = get_base_xy(hex_id)
    goal_dx, goal_dy = sample_goal_offset(goal_count, rng)
    goal_x, goal_y = bx + goal_dx, by + goal_dy

    total_steps = int(episode_length / DT)
    t = 0.0
    fitness = 0.0

    # Initial distance
    prev_dist = math.dist((bx, by), (goal_x, goal_y))

    for step in range(total_steps):
        q, dq = get_joint_states(hex_id)
        rel_dx = goal_x - bx
        rel_dy = goal_y - by
        goal_dist = math.hypot(rel_dx, rel_dy)
        ctx = Context(q=q, dq=dq, t=t, goal_dx=rel_dx, goal_dy=rel_dy, goal_dist=goal_dist)

        # Evaluate the single tree once per joint
        targets = []
        for j in range(NUM_JOINTS):
            raw = eval_node(indiv.root, ctx, j)
            angle = map_raw_to_joint_angle(raw, j)
            targets.append(angle)

        apply_joint_targets(hex_id, targets)
        p.stepSimulation()
        if use_gui and GUI_PLAYBACK_SPEED > 0:
            time.sleep(DT / GUI_PLAYBACK_SPEED)

        bx, by = get_base_xy(hex_id)
        dist = math.dist((bx, by), (goal_x, goal_y))

        # Reward = how much closer we got this step
        delta = prev_dist - dist
        fitness += delta
        prev_dist = dist

        # If reached goal, give bonus and sample a new goal
        if dist <= GOAL_RADIUS:
            fitness += GOAL_BONUS
            goal_count += 1
            goal_dx, goal_dy = sample_goal_offset(goal_count, rng)
            goal_x, goal_y = bx + goal_dx, by + goal_dy
            prev_dist = math.dist((bx, by), (goal_x, goal_y))

        t += DT

    p.disconnect()
    return fitness


def evaluate_individual(indiv: Individual, gen_index: int,
                        goal_seed: int) -> float:
    """
    Evaluate one individual and assign its fitness.
    Uses a per-generation goal seed; within the episode, a new goal is sampled when the previous is reached.
    """
    episode_length = episode_length_for_generation(gen_index)
    fit = run_episode(indiv, episode_length, goal_seed, use_gui=False)
    # Parsimony penalty (optional)
    if PARSIMONY_COEFF != 0.0:
        size = tree_node_count(indiv.root)
        fit -= PARSIMONY_COEFF * size
    indiv.fitness = fit
    return fit


def evaluate_individual_worker(args):
    """Top-level helper so ProcessPool can pickle it."""
    indiv, gen_index, goal_seed = args
    return evaluate_individual(indiv, gen_index, goal_seed)


# ============================================================
# ELITISM AND GENERATION UPDATE
# ============================================================

def get_elites(pop: List[Individual]) -> List[Individual]:
    """
    Pick elites: best ELITE_FRACTION with fitness > 0, and age limit.

    - Ignore individuals with fitness <= 0.
    - Only keep those with age_as_elite < ELITE_MAX_AGE.
    """
    if ELITE_FRACTION <= 0.0:
        return []

    sorted_pop = sorted(pop, key=lambda ind: ind.fitness, reverse=True)
    num_elites = max(1, int(ELITE_FRACTION * len(pop)))

    candidates = [ind for ind in sorted_pop if ind.fitness > 0.0]
    elites = []
    for ind in candidates:
        if len(elites) >= num_elites:
            break
        if ind.age_as_elite < ELITE_MAX_AGE:
            # Shallow copy, keep same tree
            new_ind = Individual(root=copy_tree(ind.root),
                                 fitness=ind.fitness,
                                 age_as_elite=ind.age_as_elite + 1)
            elites.append(new_ind)

    # If no positive fitness yet, you may choose to carry top individuals anyway:
    if not elites:
        best = sorted_pop[0]
        elites.append(Individual(root=copy_tree(best.root),
                                 fitness=best.fitness,
                                 age_as_elite=best.age_as_elite + 1))
    return elites


def create_offspring(pop: List[Individual], num_offspring: int) -> List[Individual]:
    """
    Fill the rest of the next generation with offspring.

    - Some offspring are sexual (crossover).
      - Of those, 80% have no mutation; 20% get mutation.
    - Remaining offspring are mutation-only (clones with mutation).
    """
    offspring = []
    while len(offspring) < num_offspring:
        r = random.random()
        if r < SEXUAL_FRACTION:
            # Sexual reproduction (two parents)
            p1 = tournament_select(pop)
            p2 = tournament_select(pop)
            child = crossover(p1, p2)

            # Of sexual children, fraction get mutation
            if random.random() < SEXUAL_MUTATED_CHILD_FRACTION:
                child = mutate_individual(child)

            offspring.append(child)
        else:
            # Mutation-only reproduction (one parent)
            parent = tournament_select(pop)
            child = mutate_individual(parent)
            offspring.append(child)
    return offspring[:num_offspring]


# ============================================================
# MAIN EVOLUTION LOOP
# ============================================================

def evolve():
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    population = init_population(size=FIRST_GEN_POP_SIZE)
    use_pool = NUM_WORKERS and NUM_WORKERS > 1
    RUN_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for gen in range(NUM_GENERATIONS):
        print(f"=== Generation {gen} ===")

        # 1) Seeded goal sequence for this generation (shared seed, local RNG per eval)
        if RANDOM_SEED is not None:
            goal_seed = RANDOM_SEED + gen
        else:
            goal_seed = random.randrange(1 << 30)

        # 2) Evaluate all individuals
        if use_pool:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=NUM_WORKERS) as ex:
                fits = list(ex.map(
                    evaluate_individual_worker,
                    [(ind, gen, goal_seed) for ind in population]
                ))
            for ind, fit in zip(population, fits):
                ind.fitness = fit
        else:
            for ind in population:
                evaluate_individual(ind, gen, goal_seed)

        fitnesses = [ind.fitness for ind in population]
        avg_fitness = sum(fitnesses) / len(fitnesses) if fitnesses else 0.0

        # 3) Sort by fitness (highest first)
        population.sort(key=lambda ind: ind.fitness, reverse=True)
        best = population[0]
        print(f"  Best fitness: {best.fitness:.4f}")
        print(f"  Avg fitness:  {avg_fitness:.4f}")
        # Extra summaries for top fractions
        for frac, label in [(0.50, "Top 50%"), (0.25, "Top 25%"), (0.10, "Top 10%")]:
            k = max(1, int(frac * len(population)))
            top_avg = sum(ind.fitness for ind in population[:k]) / k
            print(f"  {label} avg: {top_avg:.4f} (k={k})")

        # 4) Occasionally visualize the best individual in GUI
        if USE_GUI_FOR_BEST_EVERY_N_GENS and gen % USE_GUI_FOR_BEST_EVERY_N_GENS == 0:
            print("  Visualizing best individual in GUI...")
            # Visualize on the first goal of this generation
            run_episode(best,
                        episode_length_for_generation(gen),
                        goal_seed,
                        use_gui=True)

        # 5) Build next generation
        elites = get_elites(population)
        num_elites = len(elites)
        num_offspring = POP_SIZE - num_elites

        new_offspring = create_offspring(population, num_offspring)

        # 6) New population = elites + offspring
        population = elites + new_offspring
        print(f"  Elites carried: {num_elites}, Offspring: {num_offspring}")

    # After evolution, return final population (and best individual)
    population.sort(key=lambda ind: ind.fitness, reverse=True)
    # Save top 10% to disk with a timestamped folder
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = RUN_OUTPUT_DIR / f"gen{NUM_GENERATIONS}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    top_k = max(1, int(0.10 * len(population)))
    saved = []

    def serialize_node(node: Node):
        if node.is_terminal():
            return {"terminal": True, "terminal_info": node.terminal_info}
        return {
            "terminal": False,
            "func_name": node.func_name,
            "children": [serialize_node(c) for c in node.children],
        }

    for idx, indiv in enumerate(population[:top_k]):
        data = {
            "index": idx,
            "fitness": indiv.fitness,
            "tree": serialize_node(indiv.root),
            "config": {
                "NUM_JOINTS": NUM_JOINTS,
                "JOINT_LIMITS": JOINT_LIMITS,
                "TESTS_PER_INDIVIDUAL": TESTS_PER_INDIVIDUAL,
            },
        }
        out_path = run_dir / f"indiv_{idx:03d}.json"
        with out_path.open("w") as f:
            json.dump(data, f, indent=2)
        saved.append(out_path.name)

    print(f"Saved top {top_k} individuals to {run_dir}")
    print("Files:", ", ".join(saved))
    return population


if __name__ == "__main__":
    final_pop = evolve()
    best = final_pop[0]
    print("Evolution complete.")
    print("Best final fitness:", best.fitness)
