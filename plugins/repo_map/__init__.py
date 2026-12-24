"""repo_map plugin: a ranked Python symbol overview, declared as one read-only tool.

On by default (``kind: backend``); ``plugins.disabled: [repo_map]`` switches it off. The tool joins the
``file`` toolset, which is where the fork kept it, so sessions that enable ``file`` get it while the plugin is on.
The declaration and the scan live in :mod:`repo_map.repo_map`.
"""

from .repo_map import plugin

__all__ = ["plugin"]
