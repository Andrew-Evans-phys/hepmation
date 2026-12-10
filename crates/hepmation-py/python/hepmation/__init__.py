"""HEPmation: animated visual aids of QCD and particle-physics processes,
from a classical simulation with a native (Rust) engine.

  hepmation.Engine     the simulation (load a scene, step, spawn, launch)
  hepmation.Renderer   offscreen drawing of the stage (wgpu)
  hepmation.director   scene scripts in the spirit of manim (Scene, render)
"""
from ._native import *  # noqa: F401,F403
from ._native import BACKEND, PRODUCT_NAME, __version__  # noqa: F401
