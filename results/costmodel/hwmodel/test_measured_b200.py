import os, sys, json
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
import loo_study as L
from weave_moe.mega import hwmodel as hm

meas = json.load(open(HERE / "data" / "hw_measured_b200.json", encoding="utf-8"))
base_hw = L.hw_profile("sm100_nvidia_b200_152sm_ep4")

def run_with(inject, label):
    hw = L.hw_profile("sm100_nvidia_b200_152sm_ep4")
    for k, v in inject.items():
        setattr(hw, k, v)
    L.hw_profile = lambda hw_id: hw
    r = L.run_platform("b200", 200)
    cs = r["calib_summary"]
    print(f"{label:28s} calib mean={cs['mean_regret']:.4f} max={cs['max_regret']:.4f} geo/cd={cs['geomean_over_cd']:.4f}")
    return r

print("BASELINE (no measured):")
run_with({}, "fitted b_mem/t0")
print("\nFix b_mem only (stream=6859.48):")
run_with({"b_stream_gbps": meas["b_stream_gbps"]}, "b_mem measured")
print("\nFix t0 only (launch+gridsync+xsync=14.33):")
run_with({"t_launch_us": meas["t_launch_us"], "t_gridsync_us": meas["t_gridsync_us"], "t_xsync_us": meas["t_xsync_us"]}, "t0 measured")
print("\nFix both b_mem + t0:")
run_with({"b_stream_gbps": meas["b_stream_gbps"], "t_launch_us": meas["t_launch_us"], "t_gridsync_us": meas["t_gridsync_us"], "t_xsync_us": meas["t_xsync_us"]}, "b_mem+t0 measured")
