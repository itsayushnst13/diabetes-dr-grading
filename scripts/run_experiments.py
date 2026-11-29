#!/usr/bin/env python3
"""Run all experiments, analyse, save figures and a zip."""
import argparse,json,os,shutil,sys
os.environ.setdefault("MPLBACKEND","Agg")
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","src"))
from drfocal import config as C
from drfocal.analysis import analyse
from drfocal.data import get_data
from drfocal.model import get_device
from drfocal.plots import save_all
from drfocal.train import run_all

def summary_table(results):
    print("\n=== SUMMARY (mean +- SD over seeds) ===")
    print(f"{'config':24s} n  QWK            acc%          Mild  Mod   Severe        PDR           AUC>=3 AUC>=4")
    f=lambda a:f"{a[0]:.3f}±{a[1]:.3f}" if a else "  n/a  "
    for cfg,s in results["summary"].items():
        rc=s["recall"]
        print(f"{cfg:24s} {s['n']}  {f(s['qwk'])}  {s['acc'][0]*100:.1f}±{s['acc'][1]*100:.1f}  {rc['Mild'][0]:.2f}  {rc['Moderate'][0]:.2f}  {f(rc['Severe'])}  {f(rc['PDR'])}  {f(s['auc_ge3'])} {f(s['auc_ge4'])}")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--out",default="results/run")
    ap.add_argument("--synth",action="store_true"); ap.add_argument("--quick",action="store_true"); a=ap.parse_args()
    print("M3 hypothesis file SHA-256:",C.HYP_SHA256); dev=get_device()
    if not a.synth: assert dev=="cuda","A GPU is required for the full run (Colab: Runtime > Change runtime type > T4)"
    os.makedirs(a.out,exist_ok=True); data=get_data(synthetic=a.synth)
    configs=C.quick(C.CONFIGS) if (a.synth or a.quick) else C.CONFIGS
    epochs=1 if (a.synth or a.quick) else C.EPOCHS; res_path=os.path.join(a.out,"results_m4.json")
    results=run_all(data,configs,dev,res_path,epochs=epochs,pretrained=not a.synth,synthetic=a.synth)
    analyse(results,data,configs); json.dump(results,open(res_path,"w")); save_all(results,data,a.out)
    print("\nDECISION RULE VERDICT for focal loss:",results["verdict"])
    for k,v in results["prediction_checks"].items(): print(" ",k,v)
    summary_table(results)
    z=shutil.make_archive(os.path.join(os.path.dirname(os.path.abspath(a.out)),"m4_outputs"),"zip",a.out)
    print("\nSaved:",z)

if __name__=="__main__": main()
