"""Link a tensor-returning Gluon function into the Triton benchmark's TTGIR."""

import re


def rename_aliases(text, prefix):
    names = re.findall(r"^#(\w+) = ", text, re.M)
    if names:
        aliases = {name: f"#{prefix}_{name}" for name in names}
        text = re.sub(r"#(\w+)\b", lambda match: aliases.get(match[1], match[0]), text)
    lines = text.splitlines()
    return [line for line in lines if re.match(r"#\w+ = ", line)], "\n".join(
        line for line in lines if not re.match(r"#\w+ = ", line)
    )


def find_function(module, name):
    pattern = rf'^ *tt\.func private @("[^"]*\b{name}__[^"]*"|(?:[\w.]+\.)?{name}(?:__[\w.$]*)?)\('
    matches = list(re.finditer(pattern, module, re.M))
    if len(matches) != 1:
        raise ValueError(f"expected a single private TTGIR function named {name}")
    match = matches[0]
    start = module.index("{\n", match.end())
    depth = 0
    for end in range(start, len(module)):
        depth += (module[end] == "{") - (module[end] == "}")
        if depth == 0:
            return match.start(), end + 1, match[1]
    raise ValueError(f"unterminated TTGIR function {name}")


def split_parameters(text):
    params = []
    depth, start = 0, 0
    for i, char in enumerate(text):
        depth += (char in "<({[") - (char in ">)}]")
        if char == "," and depth == 0:
            params.append(text[start:i].strip())
            start = i + 1
    return params + [text[start:].strip()]


def signature(function):
    head = function[:function.index("{\n")]
    args, result = head[head.index("(") + 1:].split(") -> ", maxsplit=1)
    result = result.split(" attributes ", maxsplit=1)[0].strip()
    if not result.startswith("tensor<"):
        raise ValueError(f"expected tensor return type in {head}")
    names, types = [], []
    for param in split_parameters(args):
        name, arg_type = param.split(":", maxsplit=1)
        arg_type = re.sub(r"\s*loc\(.*\)$", "", arg_type.strip())
        arg_type = re.sub(r"\s*\{[^{}]*\}$", "", arg_type)
        names.append(name.strip())
        types.append(arg_type)
    return head, names, types, result


def linked_module(host_ir, donor_ir, donor_symbol="gluon_loop"):
    host_aliases, host = rename_aliases(host_ir, "host")
    donor_aliases, donor = rename_aliases(donor_ir, "donor")
    if '"ttng.two-ctas" = true' in donor:
        if '"ttng.two-ctas"' in host:
            host = host.replace('"ttng.two-ctas" = false', '"ttng.two-ctas" = true', 1)
        else:
            host = host.replace('module attributes {', 'module attributes {"ttng.two-ctas" = true, ', 1)
    h0, h1, _ = find_function(host, "loop_stub")
    d0, d1, donor_name = find_function(donor, donor_symbol)
    donor_function = donor[d0:d1]
    _, _, donor_types, donor_result = signature(donor_function)
    host_head, host_names, host_types, host_result = signature(host[h0:h1])
    if host_types != donor_types:
        raise ValueError(f"incompatible TTGIR loop signatures {host_types} and {donor_types}")

    # Remove noinline so the backend can see the Gluon layout and the Triton epilogue together.
    host_head = host_head.replace("attributes {noinline = true} ", "")
    donor_function = donor_function.replace("attributes {noinline = true} ", "")
    operands, types = ", ".join(host_names), ", ".join(donor_types)
    stub = (
        f"{host_head}{{\n"
        f"    %linked = tt.call @{donor_name}({operands}) : ({types}) -> {donor_result}\n"
        f"    %converted = ttg.convert_layout %linked : {donor_result} -> {host_result}\n"
        f"    tt.return %converted : {host_result}\n"
        "  }"
    )
    module = host[:h0] + stub + "\n" + donor_function + host[h1:]
    return "\n".join(host_aliases + donor_aliases + [module])
