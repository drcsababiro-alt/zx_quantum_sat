"""
run.py 

What it does:
  • QAOA mini-grid sanity runs
  • Grover A/B variants (orig + g1..g5) with configurable CEGIS rounds
  • CSV job queue with resume
  • Baseline snapshot + enrichment (tket / T-par-like / QCEC / treewidth proxy)
  • Master aggregation and quick plots
"""


import os, sys, json, time, glob, gc, math, traceback
from datetime import datetime
import numpy as np
import pandas as pd

                        
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

                                                        
for _k in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ.setdefault(_k,"1")

                        
import vqc_tdepth_sat as ultra
from vqc_tdepth_sat import Config
             
ROOT              = os.path.abspath("artifacts_paper_focus")

                         
SEED              = 42
ANGLE_TOL         = 5e-7
PBO_STRATEGY      = "maxsat"                                  
FPT_TW_THRESH     = 8

                          
DO_QAOA_MINI      = True
QAOA_N_LIST       = [4, 6]
QAOA_P_LIST       = [1, 2]

             
N_LIST            = [6, 8, 10, 12]
GROVER_ITERS      = [1]
CEGIS_ROUNDS      = [0, 6]                                
HEATMAP_EVERY     = 0                                                                    

                           
DO_BASELINE_SNAPSHOT = True
BASELINE_SUITE_YAML  = "benchmarks_ultra.yaml"               
BASELINE_SUBDIR      = "baseline_snapshot"

                                           
DO_WMC_SNAPSHOT      = False
WMC_SEARCH_GLOB      = "**/*.cnf"

                                              
JOBS_CSV         = "grover_jobs_variants.csv"
                                                                  
def base_cfg(out_dir):
    return Config(
        out_dir=out_dir,
        seed=SEED,
        angle_tol=ANGLE_TOL,
        grover_rules=True,
        grover_rule_h_mcx_h=True,
        grover_rule_x_normalize=True,
        grover_rule_iter_rounds=3,
        cegis_max_rounds=6,
        pbo_strategy=PBO_STRATEGY,
        fpt_treewidth_threshold=FPT_TW_THRESH,                                      
        write_dimacs=True,
        dimacs_all_trials=False,
        pack_zip=False
    )

VARIANTS = [
    ("orig", {
        "grover_rules": True,
        "grover_rule_h_mcx_h": True,
        "grover_rule_x_normalize": True,
        "grover_rule_iter_rounds": 3,
        "cegis_max_rounds": 3,
        "pbo_strategy": PBO_STRATEGY
    }),
    ("g1_relphase", {
        "grover_rules": True,
        "enable_relphase_mcx": True,
        "shared_ancilla_for_mcx": True,
        "grover_rule_h_mcx_h": True,
        "grover_rule_x_normalize": True,
        "grover_rule_iter_rounds": 3,
        "cegis_max_rounds": 3,
        "pbo_strategy": PBO_STRATEGY
    }),
    ("g2_hsand", {
        "grover_rules": True,
        "prefer_cz_ladder": True,
        "grover_rule_h_mcx_h": True,
        "grover_rule_x_normalize": False,
        "grover_rule_iter_rounds": 2,
        "cegis_max_rounds": 4,
        "pbo_strategy": PBO_STRATEGY
    }),
    ("g3_zmerge", {
        "grover_rules": True,
        "diffuser_z_gadget_merge": True,
        "grover_rule_h_mcx_h": True,
        "grover_rule_x_normalize": True,
        "grover_rule_iter_rounds": 4,
        "cegis_max_rounds": 4,
        "pbo_strategy": PBO_STRATEGY
    }),
    ("g4_pbias", {
        "grover_rules": True,
        "pbo_strategy": "maxsat",
        "pbo_bias_two_layers": True,
        "grover_rule_h_mcx_h": True,
        "grover_rule_x_normalize": True,
        "grover_rule_iter_rounds": 3,
        "cegis_max_rounds": 6
    }),
    ("g5_fixpoint", {
        "grover_rules": True,
        "grover_fixpoint_recipe": True,
        "grover_rule_h_mcx_h": True,
        "grover_rule_x_normalize": True,
        "grover_rule_iter_rounds": 3,
        "cegis_max_rounds": 8,
        "pbo_strategy": PBO_STRATEGY
    }),
]

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def ts(): return datetime.now().strftime("%Y%m%d_%H%M%S")

def write_env_report(root):
    ensure_dir(root)
    rep = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": SEED,
        "angle_tol": ANGLE_TOL,
        "pbo_strategy": PBO_STRATEGY,
        "fpt_treewidth_threshold": FPT_TW_THRESH,
        "HAVE_TKET": getattr(ultra, "HAVE_TKET", False),
        "HAVE_QCEC": getattr(ultra, "HAVE_QCEC", False),
        "HAVE_PYZX": getattr(ultra, "HAVE_PYZX", False),
        "HAVE_TPAR": getattr(ultra, "HAVE_TPAR", False),
    }
    p = os.path.join(root, "env_report.json")
    with open(p, "w", encoding="utf-8") as f: json.dump(rep, f, indent=2)
    print("[env] report:", p)

def safe_read_csv(p):
    try:
        return pd.read_csv(p)
    except Exception:
        return pd.DataFrame([])

def master_df(root):
    frames=[]
    for csv in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        bn=os.path.basename(csv)
        if bn.startswith(("suite_metrics","metrics","grover_ab_compare")):
            try: frames.append(pd.read_csv(csv))
            except Exception: pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame([])

def ensure_jobs_csv(path, cegis_list, iter_list, n_list, variants):
    if os.path.exists(path):
        df = safe_read_csv(path)
        need = {"cegis","iterations","n","variant","done","error"}
        if df.empty or not need.issubset(df.columns):
            df = pd.DataFrame()
        have = set((int(r.cegis), int(r.iterations), int(r.n), str(r.variant)) for _,r in df.iterrows()) if not df.empty else set()
        add=[]
        for c in cegis_list:
            for it in iter_list:
                for n in n_list:
                    for v,_ in variants:
                        if c==0 and v!="orig":                                    
                            continue
                        key=(c,it,n,v)
                        if key not in have:
                            add.append({"cegis":c,"iterations":it,"n":n,"variant":v,"done":0,"error":0})
        if df.empty:
            df = pd.DataFrame(add)
        elif add:
            df = pd.concat([df, pd.DataFrame(add)], ignore_index=True)
        df.to_csv(path, index=False)
        print(f"[jobs] {path} rows={len(df)} (added {len(add)})")
        return df

    rows=[]
    for c in cegis_list:
        for it in iter_list:
            for n in n_list:
                for v,_ in variants:
                    if c==0 and v!="orig":
                        continue
                    rows.append({"cegis":c,"iterations":it,"n":n,"variant":v,"done":0,"error":0})
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"[jobs] created {path} rows={len(df)}")
    return df

def mark(df, c, it, n, v, field, val):
    m = (df["cegis"]==c)&(df["iterations"]==it)&(df["n"]==n)&(df["variant"]==v)
    df.loc[m, field] = val
    return df

def progress(df):
    if df.empty: return "0/0 (0%)"
    tot=len(df); ok=int((df["done"]==1).sum()); err=int((df["error"]==1).sum())
    return f"{ok}/{tot} ({100.0*ok/tot:.1f}%), hibás: {err}"

def save_jobs(path, df):
    tmp=path+".tmp"; df.to_csv(tmp, index=False); os.replace(tmp, path)


def plot_quick_heatmaps(df, out_dir, title_tag=""):
    try:
        ensure_dir(out_dir)
        needed={"t_layers_sat_B","t_depth_after_B","t_layers_sat_A","t_depth_after_A"}
        if df.empty or not needed.issubset(set(df.columns)):
            return
        d=df.dropna(subset=list(needed)).copy()
        if d.empty: return

        plt.figure(figsize=(5.2,4))
        plt.scatter(d["t_layers_sat_B"], d["t_depth_after_B"], s=20, alpha=0.6, label="B")
        plt.scatter(d["t_layers_sat_A"], d["t_depth_after_A"], s=18, alpha=0.5, label="A")
        plt.xlabel("L*"); plt.ylabel("After T-depth"); plt.grid(alpha=0.3); plt.legend()
        plt.title(f"L* vs After {title_tag}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"scatter_lstar_after_{title_tag}.png"), dpi=150)
        plt.close()
    except Exception:
        pass

def enrich_baselines(df, outdir_for_dimacs=None, do_wmc=False):
    if df is None or df.empty:
        return df

                                  
    if hasattr(ultra,"try_enrich_baselines"):
        try:
            return ultra.try_enrich_baselines(df)
        except Exception as e:
            print("[baseline] module enriched:", e)
                                              
    try:
        from pytket.qasm import circuit_from_qasm_str        
        HAVE_TKET=True
    except Exception:
        HAVE_TKET=False
    try:
        import tpar        
        HAVE_TPAR=True
    except Exception:
        HAVE_TPAR=False
    try:
        import mqt.qcec as qcec        
        HAVE_QCEC=True
    except Exception:
        HAVE_QCEC=False

    if "tdepth_tket" not in df.columns: df["tdepth_tket"]=np.nan
    if "tdepth_tpar" not in df.columns: df["tdepth_tpar"]=np.nan
    if "qcec_eq"    not in df.columns: df["qcec_eq"]="unavailable"
    if "tw_est_before" not in df.columns: df["tw_est_before"]=np.nan
    if "tw_est_after"  not in df.columns: df["tw_est_after"]=np.nan

    qasm_cols=[c for c in df.columns if "qasm" in c.lower() or c.lower().endswith("_path")]

    def _tket(qasmp):
        if not HAVE_TKET: return float("nan")
        try:
            from pytket.qasm import circuit_from_qasm_str
            with open(qasmp,"r",encoding="utf-8") as f: qc=circuit_from_qasm_str(f.read())
            return float(qc.depth())
        except Exception: return float("nan")

    def _tpar(qasmp):
        if not HAVE_TPAR: return float("nan")
        try:
            import tpar
            with open(qasmp,"r",encoding="utf-8") as f: q=f.read()
            return float(tpar.tdepth_from_qasm(q))
        except Exception: return float("nan")

    def _qcec(a,b):
        if not HAVE_QCEC: return "unavailable"
        try:
            import mqt.qcec as qcec
            res=qcec.verify(a,b)
            for attr in ("status","equivalence","equivalent"):
                v=getattr(res,attr,None)
                if isinstance(v,bool): return "true" if v else "false"
                if v is not None:
                    s=str(v).lower()
                    if "equivalent" in s: return "true"
                    if "nonequivalent" in s: return "false"
            return "inconclusive"
        except Exception:
            return "inconclusive"

    def _tw_from_qasm(qasm_path):
        try:
            from qiskit import QuantumCircuit
            import networkx as nx                   
            with open(qasm_path,"r",encoding="utf-8") as f: qc=QuantumCircuit.from_qasm_str(f.read())
            t_like=set(["t","tdg"])
            def _is_tlike(inst):
                try:
                    name=inst.operation.name.lower()
                    if name in t_like: return True
                    if name in ("rz","p","u1"):
                        theta=float(inst.operation.params[0])
                        return abs((theta/(math.pi/4)) - round(theta/(math.pi/4))) < 1e-6
                except Exception: pass
                return False
            nodes=[]; edges=set()
            for i,inst in enumerate(qc.data):
                if _is_tlike(inst):
                    qubits=[q.index for q in inst.qubits]
                    nodes.append((i,tuple(qubits)))
            import itertools
            for (i,qa),(j,qb) in itertools.combinations(nodes,2):
                if set(qa) & set(qb):
                    edges.add((i,j))
            import networkx as nx
            G=nx.Graph(); G.add_nodes_from([i for i,_ in nodes]); G.add_edges_from(edges)
            try:
                tw,_=nx.approximation.treewidth_min_fill_in(G)
                return float(tw)
            except Exception:
                return float(G.number_of_edges())/max(1.0,float(G.number_of_nodes()))
        except Exception:
            return float("nan")

    for i,row in df.iterrows():
        qasm_before=None; qasm_after=None
        for c in qasm_cols:
            v=row.get(c,None)
            if isinstance(v,str) and os.path.exists(v):
                qasm_before=v; break
        for c in qasm_cols:
            if "after" in c.lower():
                v=row.get(c,None)
                if isinstance(v,str) and os.path.exists(v):
                    qasm_after=v; break

        if qasm_before:
            td=_tket(qasm_before)
            if not math.isnan(td): df.at[i,"tdepth_tket"]=td
            td=_tpar(qasm_before)
            if not math.isnan(td): df.at[i,"tdepth_tpar"]=td

        if qasm_before and math.isnan(df.at[i,"tw_est_before"]):
            df.at[i,"tw_est_before"]=_tw_from_qasm(qasm_before)
        if qasm_after and math.isnan(df.at[i,"tw_est_after"]):
            df.at[i,"tw_est_after"]=_tw_from_qasm(qasm_after)

        if qasm_before and qasm_after and df.at[i,"qcec_eq"]=="unavailable":
            df.at[i,"qcec_eq"]=_qcec(qasm_before,qasm_after)

                                                        
    if do_wmc and outdir_for_dimacs:
        if "wmc_count" not in df.columns: df["wmc_count"]=np.nan
        if "wmc_log10" not in df.columns: df["wmc_log10"]=np.nan

        cnfs = glob.glob(os.path.join(outdir_for_dimacs, WMC_SEARCH_GLOB), recursive=True)
        cnf_map = {os.path.basename(p): p for p in cnfs}

        def _wmc_dimacs(cnf_p):
            try:
                                             
                from dd.autoref import BDD
                nvars=0; clauses=[]
                with open(cnf_p,"r") as f:
                    for line in f:
                        if line.startswith("c"): continue
                        if line.startswith("p"):
                            parts=line.strip().split()
                            if len(parts)>=4: nvars=int(parts[2])
                        else:
                            lits=[int(x) for x in line.strip().split() if x!="0"]
                            if lits: clauses.append(lits)
                bdd=BDD(); vars=[f"x{i+1}" for i in range(nvars)]
                for v in vars: bdd.add_var(v)
                u=bdd.true
                for cl in clauses:
                    d=bdd.false
                    for lit in cl:
                        v=vars[abs(lit)-1]
                        term=bdd.var(v) if lit>0 else ~bdd.var(v)
                        d = d | term
                    u = u & d
                frac = bdd.count(u)                  
                cnt  = float(frac) * (2.0 ** nvars)
                return cnt
            except Exception:
                return float("nan")

        for i,row in df.iterrows():
            key = row.get("cnf_base", None)
            if isinstance(key,str) and key in cnf_map:
                cnt=_wmc_dimacs(cnf_map[key])
                df.at[i,"wmc_count"]=cnt
                if not math.isnan(cnt) and cnt>0:
                    df.at[i,"wmc_log10"]=math.log10(cnt)

    return df
                                               
def run_qaoa_mini(root):
    if not DO_QAOA_MINI:
        return
    out = os.path.join(root, "qaoa_mini")
    ensure_dir(out)
    cfg = base_cfg(out)
    cfg.pack_zip = False
    spec = {"qaoa": [{"graph":"ring", "n_list":QAOA_N_LIST, "p_list":QAOA_P_LIST}]}
    print("\n[0/3] QAOA mini-grid…")
    try:
        ultra.run_suite_spec(spec, cfg, out)
    except Exception as e:
        print("[qaoa] error:", e)

def ensure_A_baseline(run_root, n, it):
    """
    Lefuttatja (ha nincs) az A baseline-t (rules OFF) adott (n,it)-re.
    Vissza: (rowA, idirA)
    """
    base_dir = os.path.join(run_root, "A_baseline")
    ensure_dir(base_dir)
    idirA = os.path.join(base_dir, f"n{n}_it{it}")
    ensure_dir(idirA)
    csvA  = os.path.join(idirA, "metrics.csv")

    if os.path.exists(csvA):
        try:
            dfA = pd.read_csv(csvA)
            if not dfA.empty:
                return dfA.iloc[0].to_dict(), idirA
        except Exception:
            pass

                           
    cfgA = base_cfg(idirA)
    cfgA.grover_rules     = False
    cfgA.cegis_max_rounds = 0
    try:
        rowA, _ = ultra.run_instance(
            kind="grover", graph="ring", n=n, p=0, depth=0,
            cfg=cfgA, idir=idirA, grover_iters=it,
            grover_targets=[[1]*n], source_tag="grover:A_off"
        )
        pd.DataFrame([rowA]).to_csv(csvA, index=False)
        return rowA, idirA
    except Exception as e:
        print(f"[A] baseline error n={n} it={it}:", e)
        raise
                                                                                 
def compare_write(rowA, rowB, group_dir, vname):
    def g(d,k, default=np.nan):
        try:    return d.get(k, default)
        except: return default

    rec = {
        "source":           f"grover:{vname}",
        "variant":          vname,
        "kind":             g(rowB,"kind","grover"),
        "graph":            g(rowB,"graph","ring"),
        "n":                g(rowB,"n",g(rowA,"n",np.nan)),
        "iterations":       g(rowB,"iterations",g(rowA,"iterations",np.nan)),
        "t_layers_sat_A":   g(rowA,"t_layers_sat", np.nan),
        "t_layers_sat_B":   g(rowB,"t_layers_sat", np.nan),
        "t_depth_after_A":  g(rowA,"t_depth_naive_after", np.nan),
        "t_depth_after_B":  g(rowB,"t_depth_naive_after", np.nan),
        "eq_A":             g(rowA,"eq", None),
        "eq_B":             g(rowB,"eq", None),
        "qcec_A":           g(rowA,"qcec", None),
        "qcec_B":           g(rowB,"qcec", None),
        "pbo":              g(rowB,"pbo",""),
        "sumW_B":           g(rowB,"sumW", np.nan),
        "fpt_B":            g(rowB,"fpt", None),
        "Lstar_A":          g(rowA,"t_layers_sat", np.nan),
        "Lstar_B":          g(rowB,"t_layers_sat", np.nan),
    }
    rec["delta_A"]     = rec["t_depth_after_A"] - rec["t_layers_sat_A"] if pd.notna(rec["t_depth_after_A"]) and pd.notna(rec["t_layers_sat_A"]) else np.nan
    rec["delta_B"]     = rec["t_depth_after_B"] - rec["t_layers_sat_B"] if pd.notna(rec["t_depth_after_B"]) and pd.notna(rec["t_layers_sat_B"]) else np.nan
    rec["improvement"] = rec["delta_A"] - rec["delta_B"] if pd.notna(rec["delta_A"]) and pd.notna(rec["delta_B"]) else np.nan

    df = pd.DataFrame([rec])
    df = enrich_baselines(df)

    out_csv = os.path.join(group_dir, f"grover_ab_compare_{vname}.csv")
    df.to_csv(out_csv, index=False)
    print("[compare] írt:", out_csv)
    return out_csv

def run_B_variant_and_compare(run_root, n, it, cegis, vname, vflags, rowA):
    group_dir = os.path.join(run_root, f"cegis{cegis}", f"it{it}")
    ensure_dir(group_dir)
                                                                             
    vdir = os.path.join(group_dir, f"{vname}_n{n}")
    ensure_dir(vdir)
    csvB = os.path.join(vdir, "metrics.csv")

                                             
    if os.path.exists(csvB):
        try:
            dfB = pd.read_csv(csvB)
            if not dfB.empty:
                rowB = dfB.iloc[0].to_dict()
                return compare_write(rowA, rowB, group_dir, vname)
        except Exception:
            pass

              
    cfgB = base_cfg(vdir)
    cfgB.cegis_max_rounds = max(cfgB.cegis_max_rounds, int(cegis))
    for k,v in vflags.items(): setattr(cfgB, k, v)

    try:
        rowB, _ = ultra.run_instance(
            kind="grover", graph="ring", n=n, p=0, depth=0,
            cfg=cfgB, idir=vdir, grover_iters=it,
            grover_targets=[[1]*n], source_tag=f"grover:{vname}"
        )
        pd.DataFrame([rowB]).to_csv(csvB, index=False)
        return compare_write(rowA, rowB, group_dir, vname)
    except Exception as e:
        print(f"[B] error n={n} it={it} v={vname}:", e)
        raise

def run_baseline_snapshot(root_dir):
    outdir = os.path.join(root_dir, BASELINE_SUBDIR)
    ensure_dir(outdir)
    if not os.path.exists(BASELINE_SUITE_YAML):
        print("[baseline] none benchmarks_ultra.yaml – espace")
        return

    print("[baseline] suite start…")
    ultra_kwargs = dict(
        yaml_path=BASELINE_SUITE_YAML, outdir=outdir, seed=SEED, opt=0,
        dimacs_all=DO_WMC_SNAPSHOT, pack_zip=False, angle_tol=ANGLE_TOL,
        pbo="greedy", cegis_rounds=0, grover_rules=False
    )
    ultra.suite(**ultra_kwargs)

    csvp = os.path.join(outdir, "suite_metrics.csv")
    if not os.path.exists(csvp):
        print("[baseline] missing suite_metrics.csv"); return
    df = safe_read_csv(csvp)
    if df.empty:
        print("[baseline] empty suite_metrics"); return

    df2 = enrich_baselines(df, outdir_for_dimacs=outdir if DO_WMC_SNAPSHOT else None, do_wmc=DO_WMC_SNAPSHOT)
    df2.to_csv(csvp, index=False)
    print("[baseline] enriched:", csvp)
                                                  

def main():
    ensure_dir(ROOT)
    run_dir = os.path.join(ROOT, f"run_{ts()}")
    ensure_dir(run_dir)
    write_env_report(run_dir)

                         
    run_qaoa_mini(run_dir)

                                    
    print("\n[1/3] Grover A/B grid + variants")
    jobs = ensure_jobs_csv(JOBS_CSV, CEGIS_ROUNDS, GROVER_ITERS, N_LIST, VARIANTS)
    print("[jobs]", progress(jobs))

    for cegis in CEGIS_ROUNDS:
        for it in GROVER_ITERS:
            group_dir = os.path.join(run_dir, "grover_ab", f"cegis{cegis}", f"it{it}")
            ensure_dir(group_dir)
            write_env_report(group_dir)

                                               
            cache_A = {}
            for vname, vflags in VARIANTS:
                if cegis==0 and vname!="orig":
                    continue

                                                               
                todo = jobs[(jobs["cegis"]==cegis)&(jobs["iterations"]==it)&(jobs["variant"]==vname)&(jobs["done"]==0)&(jobs["error"]==0)]
                ns = [int(x) for x in todo["n"].tolist()]
                if not ns:
                    continue

                for idx,n in enumerate(ns, start=1):
                    try:                                
                        if n not in cache_A:
                            rowA, _ = ensure_A_baseline(os.path.join(group_dir,"A_cache"), n, it)
                            cache_A[n] = rowA
                        else:
                            rowA = cache_A[n]                             
                        out_csv = run_B_variant_and_compare(group_dir, n, it, cegis, vname, vflags, rowA)                                
                        jobs = mark(jobs, cegis, it, n, vname, "done", 1)
                        save_jobs(JOBS_CSV, jobs)
                        print("[jobs]", progress(jobs))

                                                     
                        if HEATMAP_EVERY and (idx % HEATMAP_EVERY == 0):
                            comp_parts = glob.glob(os.path.join(group_dir, "grover_ab_compare_*.csv"))
                            if comp_parts:
                                dfp = pd.concat([safe_read_csv(p) for p in comp_parts], ignore_index=True)
                                plot_quick_heatmaps(dfp, group_dir, title_tag=f"cegis{cegis}_it{it}")

                    except Exception as e:
                        print(f"[error] n={n} it={it} v={vname}:", e)
                        traceback.print_exc()
                        jobs = mark(jobs, cegis, it, n, vname, "error", 1)
                        save_jobs(JOBS_CSV, jobs)
                    finally:
                        gc.collect()

                                       
    print("\n[2/3] Baseline snapshot…")
    if DO_BASELINE_SNAPSHOT:
        try:
            run_baseline_snapshot(run_dir)
        except Exception as e:
            print("[baseline] error:", e)
                         
    print("\n[3/3] Master summary…")
    df_master = master_df(run_dir)
    mpath = os.path.join(run_dir, "master_metrics.csv")
    df_master.to_csv(mpath, index=False)
    print("[master]", mpath)
    print("[out]", run_dir)


if __name__ == "__main__":
    main()
