# Spatial Statistics Studio, a QGIS plugin for spatial statistics.
# Copyright (C) 2026 Olivér Kriska <gis@krsk.hu>
# SPDX-License-Identifier: GPL-2.0-or-later
#
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 2 of the
# License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY.


def classFactory(iface):
    # The translator must be in place before any tool or label is created.
    from .i18n import install_translator

    install_translator()
    from .plugin import Plugin

    return Plugin(iface)
