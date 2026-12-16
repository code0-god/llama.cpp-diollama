#!/usr/bin/env python3
"""Generate diollama_npu_config.h from one NPU hardware profile.

Source is either a gem5 config.json (system.gemmini section) or explicit
--set key=value options (they override the file). The checks port
NpuConfig::validate_gemmini (simulator/npu/include/npu/NpuConfig.h); the
derived local-address layout ports LocalAddressLayout::from
(simulator/npu/src/isa/Decoder.cc). See the DioLlama SDK specification, section 7.1.
"""

import argparse
import json
import sys

PROTOCOL_VERSION = 0x00010001
ISA_GEMMINI_AISA_V1 = 1
NPU_MAGIC = b"DIONPU\0\0"

# Order of the uint32 fields in the .diollama.npu record, after the magic.
RECORD_FIELDS = (
    "protocol_version", "isa_revision", "input_bits", "array_output_bits", "accumulator_bits", "dim",
    "spad_banks", "spad_bank_rows", "acc_banks", "acc_rows", "dma_max_bytes", "dma_bus_bits", "dataflow",
    "wired_hart", "precision",
)
CONFIG_FIELDS = RECORD_FIELDS[1:]
DATAFLOW_CODES = {"both": 0, "ws": 1, "os": 2}
PRECISION_CODES = {"int8": 0, "fp32": 1, "fp16": 2, "bf16": 3}
BRIDGE_TYPES = ("NpuBridge", "GemminiRocc")


def _pow2(value):
    return value != 0 and value & (value - 1) == 0


def validate_gemmini(cfg):
    """Raise ValueError like NpuConfig::validate_gemmini; cfg uses int dataflow."""
    if cfg["isa_revision"] != ISA_GEMMINI_AISA_V1:
        raise ValueError("Missing or unknown ISA revision / GemminiDevice needs a Gemmini configuration")
    ib, ob, ab = cfg["input_bits"], cfg["array_output_bits"], cfg["accumulator_bits"]
    precision = cfg["precision"]
    if precision not in PRECISION_CODES.values():
        raise ValueError(f"Invalid precision {precision!r}")
    if precision != PRECISION_CODES["int8"]:
        width = 32 if precision == PRECISION_CODES["fp32"] else 16
        if (ib, ob, ab) != (width, width, 32):
            raise ValueError("Floating-point precision fixes the element widths")
        if width == 16 and cfg["dataflow"] != DATAFLOW_CODES["ws"]:
            raise ValueError("FP16 and BF16 need the WS dataflow")
    if not (0 < ib <= 32 and 0 < ob <= 64 and 0 < ab <= 64 and ab % 8 == 0 and ob <= ab):
        raise ValueError("Invalid integer precision geometry")
    dim = cfg["dim"]
    if not (2 <= dim <= 65535 and _pow2(dim)):
        raise ValueError("Invalid array dimension")
    if dim * ib % 8:
        raise ValueError("Packed SPAD row must be whole bytes")
    sb, sr = cfg["spad_banks"], cfg["spad_bank_rows"]
    if sb < 2 or not _pow2(sb) or not _pow2(sr):
        raise ValueError("Invalid scratchpad geometry")
    ab_, ar = cfg["acc_banks"], cfg["acc_rows"]
    if ab_ < 2 or not _pow2(ab_) or not _pow2(ar) or ar % ab_ or not _pow2(ar // ab_):
        raise ValueError("Invalid accumulator geometry")
    if sr < dim or ar // ab_ < dim:
        raise ValueError("Bank cannot hold a full tile")
    if sb * sr > 1 << 25 or ar > 1 << 25:
        raise ValueError("Local address width overflow")
    dmax, bus = cfg["dma_max_bytes"], cfg["dma_bus_bits"]
    if not _pow2(dmax) or bus == 0 or bus % 8 or not _pow2(bus // 8) or dmax < bus // 8:
        raise ValueError("Invalid DMA geometry")
    if cfg["dataflow"] not in DATAFLOW_CODES.values():
        raise ValueError("Invalid dataflow")
    if ib % 8:
        raise ValueError("GemminiDevice requires byte-aligned input elements")
    if dmax < (dim * ib + 7) // 8 or dmax > 32768:
        raise ValueError("Gemmini DMA max bytes must fit a SPAD row and the ISA column field")
    if not 0 <= cfg["wired_hart"] <= 0xFFFFFFFF:
        raise ValueError("Invalid wired hart")


def derived_layout(cfg):
    """spad_rows, local data bits, garbage bit exactly like LocalAddressLayout::from."""
    spad_rows = cfg["spad_banks"] * cfg["spad_bank_rows"]
    data_bits = max(spad_rows.bit_length() - 1, cfg["acc_rows"].bit_length() - 1)
    return {"spad_rows": spad_rows, "local_data_bits": data_bits, "local_garbage_bit": data_bits}


def _dataflow(value):
    if isinstance(value, str) and value.lower() in DATAFLOW_CODES:
        return DATAFLOW_CODES[value.lower()]
    try:
        code = int(value)
    except (TypeError, ValueError):
        code = -1
    if code not in DATAFLOW_CODES.values():
        raise ValueError(f"Invalid dataflow {value!r} (both/ws/os or 0/1/2)")
    return code


def find_gemmini_section(tree):
    """system.gemmini if present, else the first NpuBridge/GemminiRocc object that has a dim."""
    section = tree.get("system", {}).get("gemmini") if isinstance(tree.get("system"), dict) else None
    if isinstance(section, dict):
        return section
    stack = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("type") in BRIDGE_TYPES and "dim" in node:
                return node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    raise ValueError("no system.gemmini (NpuBridge/GemminiRocc) section in config")


def config_from_gem5(path):
    with open(path, encoding="utf-8") as fh:
        section = find_gemmini_section(json.load(fh))
    cfg = {"isa_revision": section.get("isa_revision", ISA_GEMMINI_AISA_V1), "wired_hart": section.get("host_context", 0)}
    cfg["precision"] = section.get("precision", "int8")
    for name in CONFIG_FIELDS:
        if name not in cfg:
            if name not in section:
                raise ValueError(f"config section lacks {name}")
            cfg[name] = section[name]
    return cfg


def build_config(config_path=None, overrides=None):
    """Return a validated int-valued config dict (CONFIG_FIELDS)."""
    raw = config_from_gem5(config_path) if config_path else {"precision": "int8"}
    raw.update(overrides or {})
    missing = [name for name in CONFIG_FIELDS if name not in raw]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))
    cfg = {}
    for name in CONFIG_FIELDS:
        value = raw[name]
        if name == "precision":
            value = PRECISION_CODES.get(str(value).lower(), str(value))
        cfg[name] = _dataflow(value) if name == "dataflow" else int(value)
    validate_gemmini(cfg)
    return cfg


def render_header(cfg):
    layout = derived_layout(cfg)
    lines = [
        "/* Generated by dio_npu_config.py; do not edit. DioLlama SDK specification, section 7.1. */",
        "#ifndef DIOLLAMA_NPU_CONFIG_H",
        "#define DIOLLAMA_NPU_CONFIG_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define DIO_NPU_PROTOCOL_VERSION UINT32_C({PROTOCOL_VERSION:#010x})",
    ]
    for name in CONFIG_FIELDS:
        lines.append(f"#define DIO_NPU_{name.upper()} {cfg[name]}")
    lines += [
        "#define DIO_NPU_DATAFLOW_BOTH 0",
        "#define DIO_NPU_DATAFLOW_WS 1",
        "#define DIO_NPU_DATAFLOW_OS 2",
    ]
    for name, code in PRECISION_CODES.items():
        lines.append(f"#define DIO_NPU_PRECISION_{name.upper()} {code}")
    for name, value in layout.items():
        lines.append(f"#define DIO_NPU_{name.upper()} {value}")
    fields = ", ".join(f"DIO_NPU_{n.upper()}" for n in RECORD_FIELDS[1:])
    lines += [
        "",
        "#if defined(__riscv)",
        "struct dio_npu_record {",
        "    char magic[8];",
        f"    uint32_t f[{len(RECORD_FIELDS) + 3}]; /* RECORD_FIELDS order, then zero padding (80 bytes) */",
        "};",
        "static const struct dio_npu_record __attribute__((used, section(\".diollama.npu\"), aligned(8)))",
        "dio_npu_record_ = {",
        "    {'D', 'I', 'O', 'N', 'P', 'U', 0, 0},",
        f"    {{DIO_NPU_PROTOCOL_VERSION, {fields}, 0, 0, 0}},",
        "};",
        "#endif",
        "",
        "#endif /* DIOLLAMA_NPU_CONFIG_H */",
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").partition("\n")[0])
    ap.add_argument("--config", help="gem5 config.json")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="explicit field (overrides)")
    ap.add_argument("-o", "--output", default="diollama_npu_config.h")
    args = ap.parse_args(argv)
    overrides = {}
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep or key not in CONFIG_FIELDS:
            ap.error(f"--set {item!r}: expected KEY=VALUE with KEY in {', '.join(CONFIG_FIELDS)}")
        overrides[key] = value
    try:
        cfg = build_config(args.config, overrides)
    except (ValueError, OSError) as err:
        print(f"dio_npu_config: {err}", file=sys.stderr)
        return 1
    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write(render_header(cfg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
