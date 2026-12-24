"""repo_map plugin: a ranked Python symbol overview, registered as one read-only tool.

On by default (``kind: backend``); ``plugins.disabled: [repo_map]`` switches it off. The tool joins the
``file`` toolset, which is where the fork kept it, so sessions that enable ``file`` get it while the plugin is on.
The scan and handler live in :mod:`repo_map.repo_map`.
"""

from .repo_map import REPO_MAP_SCHEMA, handle_repo_map


def register(ctx):
    ctx.register_tool(
        name="repo_map",
        toolset="file",
        schema=REPO_MAP_SCHEMA,
        handler=handle_repo_map,
        emoji="🗺️",
    )
