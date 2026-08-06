"""Filesystem-backed Provider registry."""

from __future__ import annotations

import importlib
import pkgutil
import re

import so101_sim_robot.providers

from .provider_api import ProviderPlugin

PROVIDER_ID = re.compile(r"^[a-z][a-z0-9_]*$")


def provider_ids() -> list[str]:
    return sorted(
        item.name
        for item in pkgutil.iter_modules(so101_sim_robot.providers.__path__)
        if item.ispkg and PROVIDER_ID.fullmatch(item.name)
    )


def load_provider(provider_id: str) -> ProviderPlugin:
    if not PROVIDER_ID.fullmatch(provider_id) or provider_id not in provider_ids():
        raise ValueError(f"unsupported Provider: {provider_id}")
    module = importlib.import_module(f"so101_sim_robot.providers.{provider_id}.spec")
    plugin = getattr(module, "PLUGIN", None)
    descriptor = getattr(plugin, "descriptor", None)
    if plugin is None or descriptor is None or descriptor.id != provider_id:
        raise RuntimeError(f"Provider {provider_id} does not export a matching PLUGIN")
    return plugin
