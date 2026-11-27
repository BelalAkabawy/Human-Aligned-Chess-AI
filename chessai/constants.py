"""Shared tensor dimensions, importable without python-chess."""
CHANNELS = 18
ACTION_PLANES = 73
ACTION_SIZE = 8 * 8 * ACTION_PLANES
PACKED_MASK_BYTES = ACTION_SIZE // 8
