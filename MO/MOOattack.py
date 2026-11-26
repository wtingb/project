# evoxalg.py
import time
import json
import torch
import numpy as np
from evox import algorithms, workflows
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Any
from evomo.algorithms import LMOCSO, IBEA, TensorMOEAD, MOEAD, RVEA, HypE

# Assume these are your custom modules.
import MO.MOEA as MOEA
# from operators_evox import MultiScaleGradientMutation


@dataclass
class OptimizationResult:

    X: np.ndarray          # Final population decision variables.
    F: np.ndarray          # Final population objective values.
    history: np.ndarray    # Evolution history (n_gen, pop_size, n_objs).
    runtime: float         # Runtime.


class MOOattack:

    ALGORITHM_MAP = {
        'SPEA2': MOEA.SPEA2,
        'Sparse_cam': MOEA.Sparse_cam,
        'Sparse_cam_noall': MOEA.Sparse_cam_noall,
        'Sparse_cam_noeps': MOEA.Sparse_cam_noeps,
        'Sparse_cam_nocam': MOEA.Sparse_cam_nocam,
        'Sparse_cam_ratio': MOEA.Sparse_cam_ratio,
        'NSGA2': algorithms.NSGA2,
        'NSGA3': algorithms.NSGA3,
        'MOEAD': MOEAD,
        'RVEA': RVEA,
        'LMOCSO': LMOCSO,
        'IBEA': IBEA,
        'TensorMOEAD': TensorMOEAD,
        'HypE': HypE,
    }

    # Extra parameters and defaults allowed for each algorithm
    # (keeps the configuration from becoming a long if-else chain).
    # Note: the base parameters pop_size/n_objs/lb/ub/device are always injected.
    ALGO_PARAM_SPECS: Dict[str, Dict[str, Any]] = {
        # Custom attack algorithms.
        'Sparse_cam': {'problem': None, 'sparsity_ratio': 1.0, 'cam_mask': None, 'num_neighbor': 5, 'cam_sampling_ratio': 0.7},
        'Sparse_cam_noall': {'problem': None, 'sparsity_ratio': 1.0,},
        'Sparse_cam_noeps': {'problem': None, 'sparsity_ratio': 1.0, 'cam_mask': None},
        'Sparse_cam_nocam': {'problem': None, 'sparsity_ratio': 1.0, 'num_neighbor': 5},
        'Sparse_cam_ratio': {'problem': None, 'sparsity_ratio': 1.0, 'cam_mask': None, 'num_neighbor': 5, 'cam_sampling_ratio': 0.7},

        # Other algorithms: no extra parameters by default.
        'SPEA2': {},
        'NSGA2': {},
        'NSGA3': {},
        'MOEAD': {},
        'RVEA': {},
        'LMOCSO': {},
        'IBEA': {},
        'TensorMOEAD': {},
        'HypE': {},
    }

    def __init__(
        self,
        args: Any,
        problem: Any,
        original_image: torch.Tensor,
        device: str = 'cuda',
        cam_mask: torch.Tensor = None,
    ):

        self.args = self._merge_algo_params(args)
        self.alg_name = self.args.attack
        self.problem = problem
        self.pop_size = self.args.pop_size
        self.n_gen = self.args.n_gen
        self.device = device
        self.cam_mask = cam_mask

        # Set the default device.
        torch.set_default_device(device)

        # Compute the bounds automatically.
        n_var = original_image.numel()
        self.lb = torch.full((n_var,), -problem.epsilon, device=device)
        self.ub = torch.full((n_var,), problem.epsilon, device=device)

        # Initialize the algorithm instance.
        self.algorithm = self._build_algorithm()

        # Initialize the workflow.
        self.workflow = workflows.StdWorkflow(self.algorithm, self.problem)

        # Store the run history.
        self.fitness_history = []

    def _merge_algo_params(self, args: Any) -> Any:
        """Parse args.algo_params (JSON string) and merge into args.

        Priority:
        - algo_params JSON keys override existing args fields
        - existing args fields override defaults
        """

        algo_params_str = getattr(args, 'algo_params', None)
        if not algo_params_str:
            return args

        try:
            algo_params = json.loads(algo_params_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid --algo-params JSON: {e}") from e

        if not isinstance(algo_params, dict):
            raise ValueError("--algo-params must be a JSON object/dict, e.g. '{\"wD\":10,\"subN\":30}'")

        # merge onto a new namespace to avoid mutating argparse Namespace unexpectedly
        base = vars(args)
        merged = dict(base)
        merged.update(algo_params)
        return SimpleNamespace(**merged)

    def _build_algorithm(self):
        """Build the algorithm instance."""
        if self.alg_name not in self.ALGORITHM_MAP:
            raise ValueError(f"Unknown algorithm: {self.alg_name}. Supported: {list(self.ALGORITHM_MAP.keys())}")

        AlgoClass = self.ALGORITHM_MAP[self.alg_name]

        # Base parameter dictionary (shared by all algorithms).
        kwargs: Dict[str, Any] = {
            'pop_size': self.pop_size,
            'n_objs': 2,
            'lb': self.lb,
            'ub': self.ub,
            'device': self.device,
        }

        # Extra parameters (configured declaratively per algorithm).
        spec = self.ALGO_PARAM_SPECS.get(self.alg_name, None)
        if spec is None:
            # Treat undeclared algorithms as having no extra parameters.
            return AlgoClass(**kwargs)

        extra: Dict[str, Any] = {}
        for k, default_v in spec.items():
            if k == 'problem':
                extra[k] = self.problem
            elif k == 'n_generations':
                extra[k] = self.n_gen
            elif k == 'cam_mask':               # [Added] Intercept cam_mask and inject the actual tensor.
                # extra[k] = self.cam_mask
                extra[k] = self.cam_mask.flatten()
            else:
                # For algorithm-specific parameters, prefer args/algo_params and otherwise use the default.
                if hasattr(self.args, k) and getattr(self.args, k) is not None:
                    extra[k] = getattr(self.args, k)
                else:
                    extra[k] = default_v

        kwargs.update(extra)
        return AlgoClass(**kwargs)

    def run(self) -> OptimizationResult:
        self.workflow.init_step()
        self.fitness_history = []  # Reset history.

        start_time = time.time()

        step_func = self.workflow.step

        for _ in range(self.n_gen):
            step_func()
            fit = self.workflow.algorithm.fit
            self.fitness_history.append(fit.detach().cpu())

        end_time = time.time()
        runtime = end_time - start_time

        return self._format_result(runtime)

    def _format_result(self, runtime: float) -> OptimizationResult:
        """Format the output result."""
        # 1. Organize the history data.
        if self.fitness_history:
            history_tensor = torch.stack(self.fitness_history)
            history_np = history_tensor.numpy()
        else:
            history_np = np.array([])

        # 2. Get the final population.
        final_pop = self.workflow.algorithm.pop
        final_fit = self.workflow.algorithm.fit

        # Convert to NumPy.
        if isinstance(final_pop, torch.Tensor):
            final_pop = final_pop.detach().cpu().numpy()
        if isinstance(final_fit, torch.Tensor):
            final_fit = final_fit.detach().cpu().numpy()

        return OptimizationResult(
            X=final_pop,
            F=final_fit,
            history=history_np,
            runtime=runtime,
        )
