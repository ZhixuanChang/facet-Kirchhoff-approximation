"""Audit the actual SM86 V2 float kernel machine code for FP64 arithmetic."""
import re
import subprocess

KERNELS = ("trace_kernel", "visibility_kernel", "count_masks", "fields_kernel", "surface_kernel",
           "edge_fields_kernel", "pair_kernel", "edge_contract_kernel", "cast_spectrum", "checked_cast",
           "store_block", "pack_inverse", "crop_inverse", "sum_mechanisms", "component_error", "mechanism_norm",
           "background_response", "table_kernel", "target_deposit", "background_deposit", "finite_trains", "gather_spectrum")


def audit_sass(text):
    parts = re.split(r"Function : (\S+)", text)
    rows = []
    for index in range(1, len(parts), 2):
        name, body = parts[index:index+2]
        if "_layered_v2_" not in name and not name.startswith("_ZN4muss11count_masksI"):
            continue
        kernel = next((key for key in sorted(KERNELS, key=len, reverse=True)
                       if re.search(re.escape(key)+r"If(?:E|Lb)", name)), None)
        if kernel is None:
            continue
        # FP64 loads and narrowing conversions of shared preparation constants are allowed.
        operations = re.findall(r"\b(?:DADD|DMUL|DFMA|DMNMX|DSETP)\b", body)
        rows.append(dict(kernel=kernel, function=name, double_arithmetic=len(operations), opcodes=sorted(set(operations))))
    return rows


def audit_binary(binary, cuobjdump):
    result = subprocess.run([str(cuobjdump), "--dump-sass", str(binary)], capture_output=True, text=True, check=True, timeout=60)
    return audit_sass(result.stdout)
