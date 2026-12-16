# Notices and provenance

Unitree-A1-parkour is a modified and rebranded derivative of the research code
released with **Extreme Parkour with Legged Robots**. The original work is
copyright (c) 2023 Xuxin Cheng, Kexin Shi, and Deepak Pathak and is distributed
under the Creative Commons Attribution-NonCommercial 4.0 International license.

Paper authors: Xuxin Cheng, Kexin Shi, Ananye Agarwal, and Deepak Pathak.

- Project: <https://extreme-parkour.github.io>
- Paper: <https://arxiv.org/abs/2309.14341>
- Source release: <https://github.com/chengxuxin/extreme-parkour>

This derivative changes the public-facing project structure and documentation,
adds cloud training and video-capture workflows, removes environment-specific
infrastructure assumptions, and includes maintenance fixes. These changes do
not imply endorsement by the original authors or upstream maintainers.

## Bundled upstream components

- `legged_gym/` is derived from ETH Zurich's `legged_gym` and retains its
  BSD-3-Clause license and source headers.
- `rsl_rl/` is derived from ETH Zurich's `rsl_rl` and retains its BSD-3-Clause
  license and source headers.
- Portions of the training stack build on ideas or code from `skrl`.
- Robot models, meshes, textures, and dependency notices are governed by the
  licenses stored under `legged_gym/licenses/`, `legged_gym/resources/robots/`,
  and `rsl_rl/licenses/`.

Redistributors must keep the root `LICENSE`, both subpackage license files,
copyright headers, this notice, and all asset/dependency notices. The root
license limits use of the derivative material to non-commercial purposes.
