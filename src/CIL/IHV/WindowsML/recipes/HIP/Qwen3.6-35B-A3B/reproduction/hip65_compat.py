"""Portable activation lowering for the public AMD HIP EP 1.8.65."""

from __future__ import annotations

from onnx import ModelProto, NodeProto, TensorProto, helper


def lower_softplus(model: ModelProto) -> int:
    """Replace FP32 Softplus without losing tiny positive outputs to log(1 + x) rounding."""
    graph = model.graph
    targets = [node for node in graph.node if node.op_type == "Softplus" and node.domain in ("", "ai.onnx")]
    if not targets:
        return 0
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in (*graph.input, *graph.value_info, *graph.output)
        if value.type.HasField("tensor_type")
    }
    types.update({tensor.name: tensor.data_type for tensor in graph.initializer})
    for node in targets:
        if len(node.input) != 1 or len(node.output) != 1 or types.get(node.input[0]) != TensorProto.FLOAT:
            raise ValueError(f"HIP 1.8.65 lowering requires a declared FP32 Softplus input: {node.name}")

    used = {
        name
        for node in graph.node
        for name in (node.name, *node.input, *node.output)
    } | {tensor.name for tensor in graph.initializer}

    def fresh(name: str) -> str:
        candidate, suffix = name, 0
        while candidate in used:
            suffix += 1
            candidate = f"{name}_{suffix}"
        used.add(candidate)
        return candidate

    one = fresh("__hip65_softplus_one")
    zero = fresh("__hip65_softplus_zero")
    nodes: list[NodeProto] = []
    for node in graph.node:
        if node.op_type != "Softplus" or node.domain not in ("", "ai.onnx"):
            nodes.append(node)
            continue
        prefix = f"{node.name or node.output[0]}/hip65"

        def emit(op: str, inputs: list[str], label: str, output: str | None = None) -> str:
            name = fresh(f"{prefix}/{label}")
            result = output if output is not None else fresh(f"{name}:0")
            nodes.append(helper.make_node(op, inputs, [result], name=name))
            return result

        absolute = emit("Abs", [node.input[0]], "absolute")
        negative = emit("Neg", [absolute], "negative")
        exponential = emit("Exp", [negative], "exponential")
        total = emit("Add", [one, exponential], "one_plus_exp")
        difference = emit("Sub", [total, one], "rounded_exp")
        rounded_to_zero = emit("Equal", [difference, zero], "rounded_to_zero")
        denominator = emit("Where", [rounded_to_zero, one, difference], "safe_denominator")
        ratio = emit("Div", [exponential, denominator], "rounding_correction")
        logarithm = emit("Log", [total], "logarithm")
        corrected = emit("Mul", [logarithm, ratio], "corrected_logarithm")
        # Correct log(1 + z) rounding; when 1 + z rounds to 1, log1p(z) rounds to z.
        log1p = emit("Where", [rounded_to_zero, exponential, corrected], "log1p")
        positive = emit("Max", [node.input[0], zero], "positive")
        emit("Add", [positive, log1p], "output", output=node.output[0])

    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend([
        helper.make_tensor(one, TensorProto.FLOAT, [], [1]),
        helper.make_tensor(zero, TensorProto.FLOAT, [], [0]),
    ])
    return len(targets)
