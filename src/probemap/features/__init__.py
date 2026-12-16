"""Feature-module registry (SPEC 4).

The registry is deliberately task-agnostic: modules are looked up by name and
know nothing about whether they are serving Task A or Task B. Only the default
*sets* below are task-specific.
"""

from __future__ import annotations

from ..errors import UnknownModuleError
from .base import FeatureContext, FeatureModule
from .reactivity import ReactivityModule
from .ringcorr import RingCorrModule
from .seqcontext import SeqContextModule

_REGISTRY: dict[str, FeatureModule] = {
    module.name: module
    for module in (ReactivityModule(), SeqContextModule(), RingCorrModule())
}

#: Default module sets per task (SPEC 4, "Default module sets").
#: ``diffreact`` is the third Task B module and is not implemented in this
#: Task A milestone, so the Task B default is listed but not yet satisfiable.
DEFAULT_MODULES: dict[str, list[str]] = {
    "paired": ["reactivity", "seqcontext", "ringcorr"],
    "binding_site": ["reactivity", "seqcontext", "diffreact"],
}


def available_modules() -> list[str]:
    """Names of every registered feature module."""
    return sorted(_REGISTRY)


def get_module(name: str) -> FeatureModule:
    """Look up a feature module by name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY))
        extra = ""
        if name == "diffreact":
            extra = (
                " The 'diffreact' module (SPEC 4.4) belongs to Task B and is not "
                "implemented in this Task A milestone."
            )
        raise UnknownModuleError(
            f"Unknown feature module {name!r}. Registered modules: {known}.{extra}"
        ) from None


def default_modules(task: str) -> list[str]:
    """Default module list for a task (``'paired'`` or ``'binding_site'``)."""
    try:
        return list(DEFAULT_MODULES[task])
    except KeyError:
        raise UnknownModuleError(
            f"Unknown task {task!r}. Known tasks: {sorted(DEFAULT_MODULES)}."
        ) from None


def register_module(module: FeatureModule) -> None:
    """Add a module to the registry, so users can plug in their own."""
    if not module.name:
        raise UnknownModuleError("A feature module must set a non-empty .name")
    _REGISTRY[module.name] = module


__all__ = [
    "FeatureContext",
    "FeatureModule",
    "ReactivityModule",
    "RingCorrModule",
    "SeqContextModule",
    "DEFAULT_MODULES",
    "available_modules",
    "default_modules",
    "get_module",
    "register_module",
]
