"""Configuración de pytest para GridForecast.

Agrega la raíz del repositorio al pythonpath para que pytest pueda importar
los módulos de ``src/`` sin necesidad de instalar el paquete.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
