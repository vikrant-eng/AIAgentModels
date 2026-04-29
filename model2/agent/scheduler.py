"""
agent/scheduler.py
------------------
DAG-based parallel step scheduler.

Given a list of plan steps (each with optional "output" ID and "args" that may
reference previous output IDs), this module:

1. Builds a dependency graph between steps.
2. Topologically sorts to determine execution order.
3. Runs independent steps in parallel using ThreadPoolExecutor.
4. Feeds resolved outputs into dependent steps before they execute.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed, Future
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


StepFn = Callable[[Dict[str, Any], Dict[str, str]], str]
# StepFn(step_dict, resolved_outputs) -> result_string


class DAGScheduler:
    """
    Parallel / sequential DAG executor for agent plan steps.

    Parameters
    ----------
    max_workers : int
        Thread-pool size for parallel execution.
    timeout     : float
        Per-step execution timeout in seconds.
    """

    def __init__(self, max_workers: int = 4, timeout: float = 10.0):
        self.max_workers = max_workers
        self.timeout     = timeout

    # ──────────────────────────────────────────────────────────────────────
    # Public
    # ──────────────────────────────────────────────────────────────────────

    def run(
        self,
        steps:   List[Dict[str, Any]],
        step_fn: StepFn,
    ) -> Dict[str, str]:
        """
        Execute plan steps respecting dependencies.

        Parameters
        ----------
        steps   : list of step dicts with keys:
                    id, tool, action, args, kwargs, output (optional)
        step_fn : callable(step, resolved_outputs) → result_str

        Returns
        -------
        dict mapping output-id → result_string for every step.
        """
        if not steps:
            return {}

        # Assign IDs if missing
        for i, s in enumerate(steps):
            s.setdefault("id", f"s{i+1}")
            s.setdefault("output", f"r{i+1}")
            s.setdefault("args", [])
            s.setdefault("kwargs", {})

        deps   = self._build_deps(steps)
        layers = self._topological_layers(steps, deps)
        resolved: Dict[str, str] = {}

        for layer in layers:
            layer_steps = [s for s in steps if s["id"] in layer]
            if len(layer_steps) == 1:
                # Sequential — no overhead
                step = layer_steps[0]
                try:
                    result = step_fn(step, resolved)
                    resolved[step["output"]] = result
                    logger.debug("Step %s → %s", step["id"], result[:60])
                except Exception as exc:
                    resolved[step["output"]] = f"ERROR: {exc}"
                    logger.warning("Step %s failed: %s", step["id"], exc)
            else:
                # Parallel layer
                resolved.update(
                    self._run_parallel(layer_steps, step_fn, resolved)
                )

        return resolved

    # ──────────────────────────────────────────────────────────────────────
    # Dependency detection
    # ──────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_deps(
        steps: List[Dict[str, Any]],
    ) -> Dict[str, Set[str]]:
        """
        Return {step_id → set_of_step_ids_it_depends_on}.

        A step depends on step X if any of its args (as strings) contains
        the output ID of step X (e.g. "r1").
        """
        output_to_step: Dict[str, str] = {
            s["output"]: s["id"] for s in steps
        }
        deps: Dict[str, Set[str]] = {s["id"]: set() for s in steps}

        for step in steps:
            for arg in step.get("args", []):
                arg_str = str(arg)
                for out_id, producer_id in output_to_step.items():
                    if out_id in arg_str and producer_id != step["id"]:
                        deps[step["id"]].add(producer_id)

        return deps

    @staticmethod
    def _topological_layers(
        steps: List[Dict[str, Any]],
        deps:  Dict[str, Set[str]],
    ) -> List[Set[str]]:
        """
        Kahn's algorithm → list of layers (each layer can run in parallel).
        """
        in_degree: Dict[str, int] = {s["id"]: len(deps[s["id"]]) for s in steps}
        layers: List[Set[str]] = []
        remaining = {s["id"] for s in steps}

        while remaining:
            ready = {sid for sid in remaining if in_degree[sid] == 0}
            if not ready:
                # Cycle detected — just add all remaining as one layer
                logger.warning("Cycle detected in step DAG; forcing sequential.")
                layers.append(remaining.copy())
                break
            layers.append(ready)
            remaining -= ready
            for sid in remaining:
                in_degree[sid] -= len(deps[sid] & ready)

        return layers

    # ──────────────────────────────────────────────────────────────────────
    # Parallel execution
    # ──────────────────────────────────────────────────────────────────────

    def _run_parallel(
        self,
        steps:    List[Dict[str, Any]],
        step_fn:  StepFn,
        resolved: Dict[str, str],
    ) -> Dict[str, str]:
        results: Dict[str, str] = {}
        futures: Dict[Future, Dict[str, Any]] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for step in steps:
                fut = pool.submit(step_fn, step, dict(resolved))
                futures[fut] = step

            for fut in as_completed(futures, timeout=self.timeout * len(steps)):
                step = futures[fut]
                try:
                    result = fut.result(timeout=self.timeout)
                    results[step["output"]] = result
                    logger.debug("[parallel] Step %s → %s", step["id"], result[:60])
                except Exception as exc:
                    results[step["output"]] = f"ERROR: {exc}"
                    logger.warning("[parallel] Step %s failed: %s", step["id"], exc)

        return results
