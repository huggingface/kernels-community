from pathlib import Path

root = Path(__file__).resolve().parent
shader = (root / "activation.metal").read_text()
assert ')ACTIVATION_MSL"' not in shader
(root / "activation_shader_source.h").write_text(
    '#pragma once\nstatic constexpr char kActivationShaderSource[] = R"ACTIVATION_MSL(\n'
    + shader + '\n)ACTIVATION_MSL";\n'
)
