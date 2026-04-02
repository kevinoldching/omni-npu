# omni_npu/decorators.py
# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Plugin-based decorators for extending omni-npu functionality."""

from importlib.metadata import entry_points

import logging                                                                                                                                                                                                                                                          
logger = logging.getLogger(__name__)

_cached_eps = {}

def create_plugin_decorator(entry_point_group: str, pre_method: str, post_method: str):
    """
    Factory function to create a plugin-based decorator.

    Args:
        entry_point_group: The entry point group name to load plugins from
        pre_method: The method name to call before the decorated function
        post_method: The method name to call after the decorated function

    Returns:
        A decorator function that applies plugin pre/post hooks
    """
    def decorator(func):
        """Decorator that applies plugin pre/post hooks."""

        if entry_point_group not in _cached_eps:
            _cached_eps[entry_point_group] = entry_points(group=entry_point_group)
        eps = _cached_eps[entry_point_group]

        def wrapper(*args, **kwargs):
            # Load plugin classes from entry points

            plugin_list = []
            for ep in eps:
                try:
                    plugin_class = ep.load()
                    plugin_list.append(plugin_class())
                except Exception as e:
                    logger.warning(f'Failed to load plugin {ep.name}: {e}')

            # Pre-hooks: loop through all plugins
            for plugin in plugin_list:
                if hasattr(plugin, pre_method):
                    try:
                        getattr(plugin, pre_method)(*args, **kwargs)
                    except Exception as e:
                        logger.exception(f"Plugin {plugin.__class__.__name__}.{pre_method} failed: {e}")
                        raise
                else:
                    logger.warning(f'Plugin {plugin.__class__.__name__} missing method: {pre_method}')

            # Execute original function
            ret = func(*args, **kwargs)

            # Post-hooks: loop through all plugins
            for plugin in plugin_list:
                if hasattr(plugin, post_method):
                    try:
                        getattr(plugin, post_method)(*args, **kwargs)
                    except Exception as e:
                        logger.exception(f"Plugin {plugin.__class__.__name__}.{post_method} failed: {e}")
                        raise
                else:
                    logger.warning(f'Plugin {plugin.__class__.__name__} missing method: {post_method}')

            return ret
        return wrapper
    return decorator


def create_conditional_plugin_decorator(entry_point_group: str, pre_method: str, post_method: str):
    """
    Factory function to create a conditional plugin-based decorator.

    This decorator allows plugins to conditionally skip the original function
    by returning True from the pre_method. This is useful when a plugin wants
    to completely replace the original function's behavior under certain conditions.

    Args:
        entry_point_group: The entry point group name to load plugins from
        pre_method: The method name to call before the decorated function.
                    If this method returns True, the original function will be skipped.
        post_method: The method name to call after the decorated function (or after skip)

    Returns:
        A decorator function that applies plugin pre/post hooks with conditional skip

    Example:
        class MyPlugin:
            def pre_init_config(self, *args, **kwargs):
                if should_skip_original():
                    # Do replacement logic here
                    return True  # Skip original function
                return False  # Execute original function

            def post_init_config(self, *args, result=None, **kwargs):
                pass
    """
    def decorator(func):
        """Decorator that applies plugin pre/post hooks with conditional skip."""

        if entry_point_group not in _cached_eps:
            _cached_eps[entry_point_group] = entry_points(group=entry_point_group)
        eps = _cached_eps[entry_point_group]

        def wrapper(*args, **kwargs):
            # Load plugin classes from entry points

            plugin_list = []
            for ep in eps:
                try:
                    plugin_class = ep.load()
                    plugin_list.append(plugin_class())
                except Exception as e:
                    logger.warning(f'Failed to load plugin {ep.name}: {e}')

            # Pre-hooks: loop through all plugins
            skip_original = False
            for plugin in plugin_list:
                if hasattr(plugin, pre_method):
                    try:
                        if getattr(plugin, pre_method)(*args, **kwargs) is True:
                            skip_original = True
                    except Exception as e:
                        logger.exception(f"Plugin {plugin.__class__.__name__}.{pre_method} failed: {e}")
                        raise
                else:
                    logger.warning(f'Plugin {plugin.__class__.__name__} missing method: {pre_method}')

            # Execute original function unless skipped
            ret = None
            if not skip_original:
                ret = func(*args, **kwargs)

            # Post-hooks: loop through all plugins
            for plugin in plugin_list:
                if hasattr(plugin, post_method):
                    try:
                        getattr(plugin, post_method)(*args, **kwargs)
                    except Exception as e:
                        logger.exception(f"Plugin {plugin.__class__.__name__}.{post_method} failed: {e}")
                        raise
                else:
                    logger.warning(f'Plugin {plugin.__class__.__name__} missing method: {post_method}')

            return ret
        return wrapper
    return decorator


# Pre-defined decorators for common use cases
load_model_decorator = create_plugin_decorator(
    entry_point_group="omni.load_model_decorators",
    pre_method="pre_load",
    post_method="post_load"
)

# Use conditional decorator for init_config to allow plugins to skip original function
init_config_decorator = create_conditional_plugin_decorator(
    entry_point_group="omni.init_config_decorators",
    pre_method="pre_init_config",
    post_method="post_init_config"
)

prepare_inputs_decorator = create_plugin_decorator(
    entry_point_group="omni.prepare_inputs_decorators",
    pre_method="pre_prepare_inputs",
    post_method="post_prepare_inputs"
)

dsa_attn_decorator = create_plugin_decorator(
    entry_point_group="omni.dsa_attn_decorators",
    pre_method="pre_attn",
    post_method="post_attn"
)