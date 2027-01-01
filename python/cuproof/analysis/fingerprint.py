def compare_env(
    base_env: dict, cand_env: dict, ignore_clock_drift: bool = False, ignore_power_cap: bool = False
) -> list[str]:
    drifts = []
    for key in ("gpu_name", "driver_version", "cuda_version", "pcie_gen", "pcie_width"):
        bv, cv = base_env.get(key), cand_env.get(key)
        if bv and cv and bv != cv:
            drifts.append(f"{key}: {bv} -> {cv}")
    becc, cecc = base_env.get("ecc_errors", 0), cand_env.get("ecc_errors", 0)
    if cecc > becc:
        drifts.append(f"ecc_errors increased: {becc} -> {cecc}")
    elif becc > 0:
        drifts.append(f"base_ecc_errors={becc}")
    mask = ~0x7 if ignore_power_cap else ~0x3
    bthr, cthr = base_env.get("throttle_reasons", 0), cand_env.get("throttle_reasons", 0)
    if bthr & mask:
        drifts.append(f"base_throttle_reasons=0x{bthr:x}")
    if cthr & mask:
        drifts.append(f"throttle_reasons=0x{cthr:x}")
    if not ignore_clock_drift:
        for clk in ("sm_clock_mhz", "mem_clock_mhz"):
            bclk, cclk = base_env.get(clk, 0), cand_env.get(clk, 0)
            if bclk > 0 and cclk > 0 and abs(cclk - bclk) / bclk > 0.05:
                drifts.append(f"{clk}: {bclk} -> {cclk}")
    return drifts
