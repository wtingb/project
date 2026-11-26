This repository contains experimental code for multi-objective optimization based on PyTorch and EvoX, including sparse perturbations, gradient mutation, and CAM-guided initialization.


## Installation

Python 3.10 or 3.11 is recommended. Install the dependencies in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For GPU support, install the `torch` and `torchvision` builds matching your local CUDA version from the PyTorch website.

## Usage

The modules use `MO` as the top-level package name. When running examples or importing modules, the parent directory of this repository should be on the Python path, for example:

```powershell
cd ..
python -c "import MO.losses; print('import ok')"
```

`problem.py` defines the optimization problem, `MOOattack.py` wraps the attack workflow, and `MOEA/Sparse_cam.py` implements the CAM-guided sparse optimization algorithm.

## Public Version Scope

This repository does not include datasets, model weights, experiment outputs, or local configuration. Do not commit image data, checkpoints, API keys, logs, or personal paths.

This directory is a simplified code version and is not guaranteed to work out of the box.

## Code Release Statement

This repository currently provides a simplified implementation of the method described in the paper. After the paper is formally accepted, the complete source code, experimental configurations, and reproduction instructions related to the paper will be made publicly available in this repository.



