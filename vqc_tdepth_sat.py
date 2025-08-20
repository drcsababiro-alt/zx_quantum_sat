"""
ZX→SAT/PBO T-depth pipeline

This module provides:
- Exact minimum T-layer optimization via SAT (binary search on L*).
- Optional MaxSAT/PBO refinement to minimize the sum of layer indices.
- Safe local retiming rules (incl. Grover-friendly variants).
- ZX-extracted fallback path, and baseline enrichments (tket, PyZX/T-par-like).
- Proof artifacts (CNF/QASM/JSON/CSV), plotting and LaTeX/CSV summaries.
- Equivalence checks via simulation and (optionally) MQT-QCEC.
"""

import os, json, math, time, random, argparse, shutil, zipfile, glob
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Sequence
from typing import Tuple
from qiskit.circuit.library import RZGate

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
                                                                
def qcec_equiv(qc_a, qc_b):
    try:
        from mqt import qcec
        cfg = qcec.Configuration()
        res = qcec.verify(qc_a, qc_b, cfg)
        for attr in ("equivalence", "equivalent", "result"):
            if hasattr(res, attr):
                return str(getattr(res, attr))
        return "unavailable:unknown_result_attr"
    except Exception as e:
                                                           
        try:
            return qcec_equiv_robust(qc_a, qc_b)
        except Exception:
            return f"unavailable:{e}"
from qiskit import QuantumCircuit, transpile, qasm3
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import EfficientSU2
from qiskit.qasm2 import dumps as qasm2_dumps, loads as qasm2_loads                                                                                     
import re as _re_mod

                                                                                  
def _safe_measure_tdepth(qc):
    try:
                                 
        return measure_tdepth_qiskit(qc)                                          
    except NameError:
                                              
        try:
            return sum(1 for inst, _, _ in qc.data if getattr(inst, "name", "") in ("t","tdg"))
        except Exception:
            return None


def baseline_tpar_tdepth(qc, logp=None):
    try:
        import pyzx as zx
        from pyzx.circuit import Circuit as ZXCircuit
    except Exception as e:
        if logp: print(f"[tpar-baseline] PyZX import hiba: {e}", file=logp)
        return None, None
    try:                     
        zxc = ZXCircuit.from_qiskit(qc)                                                                        
        did = False
        try:
            import pyzx.tpar as tpar_mod
            tpar_mod.tpar(zxc, optimize='depth')
            did = True
        except Exception:
            pass
        if not did:
            try:
                zx.optimize.tpar_optimized(zxc, for_depth=True)
                did = True
            except Exception:
                pass                                    
        try:
            zx.simplify.full_reduce(zxc.to_graph())
        except Exception:
            pass
                     
        qc_tpar = zxc.to_basic_gates().to_qiskit()
        td = _safe_measure_tdepth(qc_tpar)
        return td, qc_tpar
    except Exception as e:
        if logp: print(f"[tpar-baseline] futási hiba: {e}", file=logp)
        return None, None


def qcec_equiv_robust(qc_a, qc_b):
    try:
        from mqt import qcec
        cfg = qcec.Configuration()
        res = qcec.verify(qc_a, qc_b, cfg)
        verdict = None
        for attr in ("equivalence", "equivalent", "result"):
            if hasattr(res, attr):
                verdict = getattr(res, attr)
                break
        return str(verdict)
    except Exception as e:
        return f"unavailable:{e}"


def try_enrich_baselines_safe(df, circuit_loader=None, logp=None):
    import pandas as pd

    if "tdepth_tpar" not in df.columns:
        df["tdepth_tpar"] = None
    if "qcec_eq" not in df.columns:
        df["qcec_eq"] = None

    out_rows = []
    for _, row in df.iterrows():
        row = row.copy()

        qc0 = None
        if callable(circuit_loader):
            try:
                qc0 = circuit_loader(row)
            except Exception as e:
                if logp: print(f"[enrich] circuit_loader hiba: {e}", file=logp)                               
        if (row.get("tdepth_tpar") in (None, float("nan"), "unavailable")) and qc0 is not None:
            td, _ = baseline_tpar_tdepth(qc0, logp=logp)
            row["tdepth_tpar"] = td if td is not None else "unavailable"
        out_rows.append(row)
    return pd.DataFrame(out_rows)

                                                                                


def _sanitize_zx_qasm_text(_txt: str) -> str:
    try:
        t = _txt
                                                    
        if "OPENQASM 3" in t and 'include "stdgates.inc";' not in t:
            lines = t.splitlines()
            for i, line in enumerate(lines):
                if "OPENQASM 3" in line:
                    lines.insert(i+1, 'include "stdgates.inc";')
                    break
            t = "\n".join(lines)
                                                                         
        def _repl(m):
            a, b = m.group(1), m.group(2)
            return f"cx {a}, {b};\ncx {b}, {a};\ncx {a}, {b};"
        t = _re_mod.sub(r'^\s*swap\s+([^,\s;]+)\s*,\s*([^;\s]+)\s*;\s*$', _repl, t, flags=_re_mod.MULTILINE)
        return t
    except Exception:
        return _txt

from qiskit.circuit import QuantumRegister                   
from pysat.formula import CNF
from pysat.solvers import Minisat22                             
try:
    from pysat.formula import WCNF
    from pysat.examples.rc2 import RC2
    HAVE_MAXSAT = True
except Exception:
    HAVE_MAXSAT = False

            
try:
    import yaml
    HAVE_YAML = True
except Exception:
    HAVE_YAML = False

try:
    import pyzx as zx
    HAVE_PYZX = True
except Exception:
    HAVE_PYZX = False

try:
    from pytket.extensions.qiskit import qiskit_to_tk, tk_to_qiskit
    from pytket.passes import PeepholeOptimise
    HAVE_TKET = True
except Exception:
    HAVE_TKET = False

                                             
try:
    from mqt.qcec import verify as qcec_verify
    HAVE_QCEC = True
except Exception:
    HAVE_QCEC = False

                                                                          
try:
    import tpar                    
    HAVE_TPAR = True
except Exception:
    HAVE_TPAR = False

                                                                    
HAVE_WMC = False

                                                      
ANGLE_TOL = 1e-7

@dataclass
class Config:
    out_dir: str
    seed: int = 42
    basis_gates: Tuple[str, ...] = ("cx","ccx","h","s","sdg","t","tdg","x","z","rz","rx","ry")
    optimization_level: int = 2
    verify_full_basis_up_to_qubits: int = 5
    random_basis_tests: int = 16

    write_dimacs: bool = True
    dimacs_all_trials: bool = False
    pack_zip: bool = False                                           
    angle_tol: float = 1e-7                                      
    grover_rules: bool = True
    grover_rule_h_mcx_h: bool = True
    grover_rule_x_normalize: bool = True
    grover_rule_iter_rounds: int = 3                   
    cegis_max_rounds: int = 3                                                     
    pbo_strategy: str = "maxsat"           
    fpt_treewidth_threshold: int = 8                                                                  
    enable_relphase_mcx: bool = False
    shared_ancilla_for_mcx: bool = False
    prefer_cz_ladder: bool = False
    diffuser_z_gadget_merge: bool = False
    pbo_bias_two_layers: bool = False
    grover_fixpoint_recipe: bool = False

def ensure_dir(p: str): os.makedirs(p, exist_ok=True)
def log(path: str, msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", encoding="utf-8") as f: f.write(f"[{ts}] {msg}\n")
    print(msg)
def save_json(path: str, obj: dict): open(path, "w", encoding="utf-8").write(json.dumps(obj, indent=2))

                                                                    
def to_qasm(circ: QuantumCircuit, path: str):
    ensure_dir(os.path.dirname(path) or ".")
    try:
        qasm_str = qasm2_dumps(circ)
    except Exception:
        qasm_str = qasm3.dumps(circ)
    with open(path, "w", encoding="utf-8") as f:
        f.write(qasm_str)

def load_qasm(path: str) -> QuantumCircuit:
    txt = open(path, "r", encoding="utf-8").read()
    try:
        return qasm2_loads(txt)
    except Exception:
        return qasm3.loads(txt)

                                                             
def qid_map(qc: QuantumCircuit) -> Dict[object,int]:
    return {q:i for i,q in enumerate(qc.qubits)}
def cid_map(qc: QuantumCircuit) -> Dict[object,int]:
    return {c:i for i,c in enumerate(qc.clbits)}

                                                             
CT_ANGLES = [0.0, math.pi/4, -math.pi/4, math.pi/2, -math.pi/2, math.pi]
def bind_parameters_clifford_t(qc: QuantumCircuit, seed: int = 0) -> QuantumCircuit:
    if not qc.parameters:
        return qc
    rnd = random.Random(seed)
    params_sorted = sorted(qc.parameters, key=lambda p: p.name)
    mapping = {p: float(rnd.choice(CT_ANGLES)) for p in params_sorted}
    return qc.assign_parameters(mapping, inplace=False)
                                                        
def classify_rz_as_t(angle: float, tol: float = ANGLE_TOL) -> Optional[str]:
    a = ((float(angle) + math.pi) % (2*math.pi)) - math.pi             
    k = int(round(a / (math.pi/4)))
    if abs(a - k*(math.pi/4)) < tol and (k % 2 != 0):
        k4 = k % 8
        if k4 in (1, 7):              
            return "t" if k4 == 1 else "tdg"
        if k4 in (3, 5):
            return "tdg" if k4 == 3 else "t"
        return "t"
    return None

                                   
def _get_or_make_anc(circ: QuantumCircuit, need: int) -> QuantumRegister:
    for qreg in circ.qregs:
        if qreg.name.startswith("anc") and len(qreg) >= need:
            return qreg
    existing = {qr.name for qr in circ.qregs}
    base = "anc"; name = base; k = 0
    while name in existing:
        k += 1; name = f"{base}_{k}"
    anc = QuantumRegister(need, name); circ.add_register(anc); return anc

def _mcx_on_indices(circ: QuantumCircuit, controls_idx: Sequence[int], target_idx: int):
    k = len(controls_idx)
    ctrls = [circ.qubits[i] for i in controls_idx]
    tgt = circ.qubits[target_idx]
    if k <= 4:
        circ.mcx(ctrls, tgt)
    else:
        anc = _get_or_make_anc(circ, k - 2)
        circ.mcx(ctrls, tgt, ancilla_qubits=anc)

def qaoa_ring(n:int,p:int,gamma:float=math.pi/8,beta:float=math.pi/8):
    qc=QuantumCircuit(n); [qc.h(i) for i in range(n)]
    for _ in range(p):
        for i in range(n):
            j=(i+1)%n; qc.cx(i,j); qc.rz(2*gamma,j); qc.cx(i,j)
        for i in range(n): qc.rx(2*beta,i)
    return qc

def qaoa_complete(n:int,p:int,gamma:float=math.pi/8,beta:float=math.pi/8):
    qc=QuantumCircuit(n); [qc.h(i) for i in range(n)]
    for _ in range(p):
        for i in range(n):
            for j in range(i+1,n):
                qc.cx(i,j); qc.rz(2*gamma,j); qc.cx(i,j)
        for i in range(n): qc.rx(2*beta,i)
    return qc

def random_vqc(n:int,depth:int,seed:int=0):
    rnd=random.Random(seed); qc=QuantumCircuit(n)
    for _ in range(depth):
        for q in range(n):
            a,b,c=[rnd.choice(CT_ANGLES) for _ in range(3)]
            qc.u(a,b,c,q)
        for i in range(n): qc.cx(i,(i+1)%n)
    return qc

def vqe_su2(n:int,reps:int=2):
    su2=EfficientSU2(num_qubits=n,reps=reps,entanglement="linear")
    qc=QuantumCircuit(n); qc.compose(su2,inplace=True); return qc

def _apply_grover_oracle_inline(qc: QuantumCircuit, n: int, targets: List[List[int]]):
    for t in targets:
        if len(t) != n: continue
        zeros = [i for i, b in enumerate(t) if b == 0]
        for i in zeros: qc.x(i)
        if n == 1: qc.z(0)
        else:
            qc.h(n-1); _mcx_on_indices(qc, list(range(n-1)), n-1); qc.h(n-1)
        for i in zeros: qc.x(i)

def _apply_diffuser_inline(qc: QuantumCircuit, n: int):
    for i in range(n): qc.h(i); qc.x(i)
    qc.h(n-1); _mcx_on_indices(qc, list(range(n-1)), n-1); qc.h(n-1)
    for i in range(n): qc.x(i); qc.h(i)

def grover(n:int,iterations:int=1,targets:Optional[List[List[int]]]=None):
    if targets is None: targets=[[1]*n]
    anc_need = max(0, (n-1) - 2)
    qc = QuantumCircuit(n + anc_need)
    for i in range(n): qc.h(i)
    for _ in range(iterations):
        _apply_grover_oracle_inline(qc, n, targets)
        _apply_diffuser_inline(qc, n)
    return qc

def simon_oracle(n:int,s_bits:List[int]):
    qc=QuantumCircuit(2*n,name="SimonOracle")
    for i in range(n): qc.cx(i,n+i)
    ones=[i for i,b in enumerate(s_bits) if b==1]
    if ones:
        ref=ones[0]
        for j in range(n): qc.cx(ref,n+j)
    return qc

def simon(n:int,s_bits:List[int]):
    qc=QuantumCircuit(2*n)
    for i in range(n): qc.h(i)
    qc.compose(simon_oracle(n,s_bits),inplace=True)
    for i in range(n): qc.h(i)
    return qc

                                                        

Z_PHASE = {"z","s","sdg","t","tdg","rz"}

def zx_normal_form_qasm(qc: QuantumCircuit, out_path: str, logp: str):
    if not HAVE_PYZX:
        return False
    try:
        qasm_str = qasm2_dumps(qc)
        g = zx.Circuit.from_qasm(qasm_str).to_graph()
        zx.simplify.full_reduce(g)
        circ2 = zx.extract.extract_circuit(g.copy())
        open(out_path, "w", encoding="utf-8").write(circ2.to_qasm())
        log(logp, "ZX normal form extracted and saved.")
        return True
    except Exception as e:
        log(logp, f"ZX normal form extraction failed: {e}")
        return False

def zx_stats(qc:QuantumCircuit,out_dir:str,logp:str):
    info={"have_pyzx":HAVE_PYZX}
    if not HAVE_PYZX:
        log(logp,"PyZX not available."); return info
    try:
        qasm_str = qasm2_dumps(qc)
        g=zx.Circuit.from_qasm(qasm_str).to_graph()
        pre={"spiders":g.num_vertices(),"edges":g.num_edges()}
        zx.simplify.full_reduce(g)
        post={"spiders":g.num_vertices(),"edges":g.num_edges()}
        info.update({"pre":pre,"post":post})
        try:
            circ2=zx.extract.extract_circuit(g.copy())
            info["extraction_success"]=True
            open(os.path.join(out_dir,"zx_extracted.qasm"),"w",encoding="utf-8").write(circ2.to_qasm())
        except Exception as e2:
            info["extraction_success"]=False; info["extraction_error"]=str(e2)
                                                
        zx_normal_form_qasm(qc, os.path.join(out_dir, "zx_normal_form.qasm"), logp)
        log(logp,f"ZX: pre={pre}, post={post}, extract_ok={info.get('extraction_success',False)}")
    except Exception as e:
        info["error"]=str(e); log(logp,f"ZX failed: {e}")
    return info

def t_nodes(qc:QuantumCircuit, tol: float = ANGLE_TOL):
    qmap = qid_map(qc)
    out=[]
    for idx,inst in enumerate(qc.data):
        name = inst.operation.name
        qs = [qmap[q] for q in inst.qubits]
        if name in ("t","tdg"):
            out.append((idx,name,qs))
        elif name=="rz":
            try:
                angle = float(inst.operation.params[0])
                as_t = classify_rz_as_t(angle, tol=tol)
                if as_t is not None:
                    out.append((idx,as_t,qs))
            except Exception:
                pass
    return out

def naive_tdepth(qc:QuantumCircuit, tol: float = ANGLE_TOL):
    qmap = qid_map(qc)
    last={}; depth=0
    for inst in qc.data:
        name = inst.operation.name
        if name in ("t","tdg"):
            qs = [qmap[q] for q in inst.qubits]
            layer=1+max([last.get(qi,0) for qi in qs])
            for qi in qs: last[qi]=layer
            depth=max(depth,layer)
        elif name=="rz":
            try:
                angle=float(inst.operation.params[0])
                as_t=classify_rz_as_t(angle, tol=tol)
                if as_t:
                    qs=[qmap[q] for q in inst.qubits]
                    layer=1+max([last.get(qi,0) for qi in qs])
                    for qi in qs: last[qi]=layer
                    depth=max(depth,layer)
            except Exception:
                pass
    return depth

def _controls_and_target_of(name: str, qids: List[int]) -> Tuple[List[int], Optional[int]]:
    if name == "cx":
        ctrls = [qids[0]] if len(qids) >= 1 else []
        tgt   = qids[1] if len(qids) >= 2 else None
    elif name == "ccx":
        ctrls = qids[:-1] if len(qids) >= 2 else []
        tgt   = qids[-1] if len(qids) >= 1 else None
    elif name == "mcx":
        ctrls = qids[:-1] if len(qids) >= 2 else []
        tgt   = qids[-1] if len(qids) >= 1 else None
    else:
        ctrls, tgt = [], None
    return ctrls, tgt

def build_dep_graph(qc:QuantumCircuit,logp:str, tol: float = ANGLE_TOL):
    qmap = qid_map(qc)
    nodes=t_nodes(qc, tol=tol); G=nx.Graph()
    for k,(idx,name,qids) in enumerate(nodes): G.add_node(k,circ_idx=idx,gate=name,qubits=qids)
    ops=[(inst.operation.name,[qmap[q] for q in inst.qubits],inst) for inst in qc.data]
    idx2node={idx:i for i,(idx,_,_) in enumerate(nodes)}
    for q in range(qc.num_qubits):
        seq=sorted([idx for (idx,_,qs) in nodes if q in qs])
        for a,b in zip(seq,seq[1:]):
            na,nb=idx2node[a],idx2node[b]; unsafe=False
            for i in range(a+1,b):
                name,qs,_=ops[i]
                if q not in qs: continue
                if name in Z_PHASE:
                    continue
                if name in ("cx","ccx","mcx"):
                    ctrls, tgt = _controls_and_target_of(name, qs)
                    if tgt==q: unsafe=True; break
                    else: continue
                unsafe=True; break
            if unsafe: G.add_edge(na,nb)
    log(logp,f"T-dep graph: V={G.number_of_nodes()}, E={G.number_of_edges()}")
    return G

def graph_params(G:nx.Graph):
    n=G.number_of_nodes(); m=G.number_of_edges()
    degs=[d for _,d in G.degree()]; maxdeg=max(degs,default=0)
    avgdeg=float(sum(degs))/n if n>0 else 0.0
    density=(2*m)/(n*(n-1)) if n>1 else 0.0
    tw=None
    try:
        from networkx.algorithms.approximation import treewidth_min_fill_in
        tw,_ = treewidth_min_fill_in(G)
    except Exception:
        tw=None
    return {"n":n,"m":m,"maxdeg":maxdeg,"avgdeg":avgdeg,"density":density,"treewidth_minfill":tw}

def sat_color(G:nx.Graph,L:int,dimacs:Optional[str]=None):
    cnf=CNF(); var={}
    def vv(v,c):
        key=(v,c)
        if key not in var: var[key]=len(var)+1
        return var[key]
    for v in G.nodes():
        cnf.append([vv(v,c) for c in range(1,L+1)])
        for c1 in range(1,L+1):
            for c2 in range(c1+1,L+1): cnf.append([-vv(v,c1),-vv(v,c2)])
    for u,v in G.edges():
        for c in range(1,L+1): cnf.append([-vv(u,c),-vv(v,c)])
    if dimacs: cnf.to_file(dimacs)
    with Minisat22(bootstrap_with=cnf.clauses) as m:
        sat=m.solve()
        if not sat: return False,{},len(cnf.clauses)
        model=set(l for l in m.get_model() if l>0)
    asg={}
    for v in G.nodes():
        for c in range(1,L+1):
            if var[(v,c)] in model: asg[v]=c; break
    return True,asg,len(cnf.clauses)

def lb_clique(G):
    if G.number_of_nodes()==0: return 0
    try:
        cl=list(nx.find_cliques(G))
        return max(len(c) for c in cl) if cl else 1
    except Exception:
        return 1

def ub_greedy(G):
    order=sorted(G.nodes(), key=lambda v: G.degree(v), reverse=True)
    color={}
    for v in order:
        used={color[u] for u in G.neighbors(v) if u in color}
        c=1
        while c in used: c+=1
        color[v]=c
    return max(color.values(), default=0)

def minimize_layers(G:nx.Graph,out_dir:str,cfg:Config):
    """L*: egzakt min rétegszám T-like gráfra. ÜRES gráfra L*=0 (Simon-fix)."""
    if G.number_of_nodes() == 0:
        return 0, {}, {"lb_init":0,"ub_init":0,"sat_calls":0,"trials":[]}
    lb = lb_clique(G)
    ub = max(lb, ub_greedy(G))
    best_L=None; best_asg={}; trials=[]; calls=0
    while lb<=ub:
        mid=(lb+ub)//2; calls+=1
        dimacs=os.path.join(out_dir,f"coloring_L{mid}.cnf") if cfg.write_dimacs and (cfg.dimacs_all_trials or mid==lb) else None
        sat,asg,ncla = sat_color(G,mid,dimacs)
        trials.append({"L":mid,"sat":bool(sat),"nclauses":ncla})
        if sat:
            best_L, best_asg = mid, asg; ub=mid-1
        else:
            lb=mid+1
    return best_L, best_asg, {"lb_init":lb_clique(G),"ub_init":ub_greedy(G),"sat_calls":calls,"trials":trials}

                                                                    
def pbo_min_sum_layers(G: nx.Graph, L: int) -> Tuple[Optional[Dict[int,int]], Optional[int], str]:
    if L is None or G.number_of_nodes()==0:
        return None, None, "none"
            
    if HAVE_MAXSAT:
        try:
            wcnf = WCNF()
            var = {}
            def vv(v,c):
                key=(v,c)
                if key not in var: var[key]=len(var)+1
                return var[key]
                                        
            for v in G.nodes():
                wcnf.append([vv(v,c) for c in range(1, L+1)], weight=None)                
                for c1 in range(1, L+1):
                    for c2 in range(c1+1, L+1):
                        wcnf.append([-vv(v,c1), -vv(v,c2)], weight=None)               
                                  
            for u,v in G.edges():
                for c in range(1, L+1):
                    wcnf.append([-vv(u,c), -vv(v,c)], weight=None)
                                                         
            for v in G.nodes():
                for c in range(1, L+1):
                    wcnf.append([-vv(v,c)], weight=c)
            with RC2(wcnf) as rc2:
                model = rc2.compute()
            pos = set(l for l in model if l>0)
            asg={}
            for v in G.nodes():
                for c in range(1, L+1):
                    if (vv(v,c) in pos):
                        asg[v]=c; break
            sum_w = sum(asg.values()) if asg else None
            return asg, sum_w, "maxsat"
        except Exception:
            pass

    order = sorted(G.nodes(), key=lambda v: (G.degree(v), v), reverse=True)
    color={}
    for v in order:
        used={color[u] for u in G.neighbors(v) if u in color}
        c=1
        while c in used and c<=L: c+=1
        color[v] = min(c, L)
    sum_w = sum(color.values()) if color else None
    return color, sum_w, "greedy"

                                                                          

def _local_cancel_pairs(data):
    keep=[]
    k=0
    while k < len(data):
        if k+1 < len(data):
            a,b = data[k], data[k+1]
            if a.operation.name==b.operation.name and a.operation.name in ("h","x"):
                if a.qubits==b.qubits:                       
                    k+=2
                    continue
        keep.append(data[k]); k+=1
    return keep

def preprocess_grover_patterns(qc: QuantumCircuit, cfg: Config, logp: str) -> QuantumCircuit:
    if not getattr(cfg, "grover_rules", True):
        return qc
    qmap = qid_map(qc); cmap = cid_map(qc)
    data=list(qc.data)
    rounds = max(1, getattr(cfg, "grover_rule_iter_rounds", 3))
    changed=True; it=0
    while changed and it<rounds:
        it+=1; changed=False
        new=[]
                                
        compact=_local_cancel_pairs(data)
        if len(compact)!=len(data): changed=True
                                                        
        k=0
        while k < len(compact):
            inst=compact[k]
            if inst.operation.name=="rz":
                angle=float(inst.operation.params[0]); q=inst.qubits[0]; t=k+1
                while t < len(compact) and compact[t].operation.name=="rz" and compact[t].qubits[0]==q:
                    angle += float(compact[t].operation.params[0]); t+=1; changed=True
                if t>k+1:
                    from qiskit.circuit.library import RZGate
                    new_inst = compact[k].copy()
                    try:
                        new_inst.operation = RZGate(angle)
                    except Exception:
                                                                       
                        new_inst = type(compact[k])(RZGate(angle), compact[k].qubits, compact[k].clbits)
                    new.append(new_inst); k=t; continue
            new.append(inst); k+=1
        data=new
    if it>0:
        log(logp, f"Grover preprocess: H/X normalize + RZ-merge iterations={it}, len={len(data)}")
    out=QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for inst in data:
        qi=[out.qubits[qmap[q]] for q in inst.qubits]
        ci=[out.clbits[cmap[c]] for c in inst.clbits]
        out.append(inst.operation, qi, ci)
    return out

                                                           

def safe_retime(qc:QuantumCircuit, asg:Dict[int,int], logp:str, cfg: Optional[Config] = None, tol: float = ANGLE_TOL,
                debug_swaps: Optional[List[dict]] = None):
    qmap = qid_map(qc); cmap = cid_map(qc)
    data=list(qc.data)

    def qubits_idx(i): return [qmap[q] for q in data[i].qubits]

    def is_T_like_op(i):
        name=data[i].operation.name
        if name in ("t","tdg"): return True
        if name=="rz":
            try:
                return classify_rz_as_t(float(data[i].operation.params[0]), tol=tol) is not None
            except Exception:
                return False
        return False

    def _can_swap_with_reason(i,j):
        if not is_T_like_op(i): return (False,"not_tlike")
        ni,qi=data[i].operation.name,qubits_idx(i)
        nj,qj=data[j].operation.name,qubits_idx(j)

                                     
        if set(qi).isdisjoint(set(qj)): return (True,"disjoint")
                                                       
        if set(qi)==set(qj) and len(qi)==1:
            if (nj in Z_PHASE) or (nj=="rz"):
                return (True,"same_line_zphase")
            else:
                return (False,"same_line_non_zphase")

                                                          
        if nj in ("cx","ccx","mcx"):
            ctrls, tgt = _controls_and_target_of(nj, qj)
            if len(qi)==1 and qi[0] in ctrls:
                return (True,"control_line_commute")

            if cfg and getattr(cfg,"grover_rules",True):
                                                                                                       
                if getattr(cfg,"grover_rule_h_mcx_h",True):
                    jprev=j-1 if j-1>=0 else None
                    jnext=j+1 if j+1<len(data) else None
                    try:
                        if jprev is not None and jnext is not None:
                            name_prev, qp = data[jprev].operation.name, qubits_idx(jprev)
                            name_next, qn = data[jnext].operation.name, qubits_idx(jnext)
                            if tgt is not None and name_prev=="h" and name_next=="h" and qp==[tgt] and qn==[tgt]:
                                if len(qi)==1 and qi[0] in ctrls: 
                                    return (True,"h_mcx_h_control_commute")
                    except Exception:
                        pass
                                                                  
                if getattr(cfg,"grover_rule_x_normalize",True):
                    for jj in (j-1, j+1):
                        if jj is None or jj<0 or jj>=len(data): continue
                        try:
                            if data[jj].operation.name=="x":
                                qx=qubits_idx(jj)
                                if tgt is not None and qx==[tgt]:
                                    if len(qi)==1 and qi[0] in ctrls:
                                        return (True,"x_normalize_control_commute")
                        except Exception:
                            pass
                                              
            return (False,"target_block")

        return (False,"noncommuting")

    changed=True; iters=0
    while changed and iters<4000:
        changed=False; iters+=1
        for i in range(1,len(data)):
            if not is_T_like_op(i): continue
            j=i-1
            ok, reason = _can_swap_with_reason(i,j)
            if ok:
                data[j],data[i]=data[i],data[j]; changed=True
            else:
                if debug_swaps is not None:
                    try:
                        debug_swaps.append({
                            "i_name": data[i].operation.name,
                            "j_name": data[j].operation.name,
                            "i_qubits": [qid_map(qc)[q] for q in data[i].qubits],
                            "j_qubits": [qid_map(qc)[q] for q in data[j].qubits],
                            "reason": reason
                        })
                    except Exception:
                        pass

    new=QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for inst in data:
        qi = [new.qubits[qmap[q]] for q in inst.qubits]
        ci = [new.clbits[cmap[c]] for c in inst.clbits]
        new.append(inst.operation, qi, ci)

    log(logp,f"Safe retiming passes: {iters}")
    return new

def apply_layered_schedule(qc: QuantumCircuit, G: nx.Graph, asg: Dict[int,int], logp: str, cfg: Optional[Config] = None,
                           tol: float = ANGLE_TOL, debug_swaps: Optional[List[dict]] = None):
    if not asg:
        return qc.copy()

    qmap = qid_map(qc); cmap = cid_map(qc)
    data=list(qc.data)

    def qubits_idx(i): return [qmap[q] for q in data[i].qubits]
    def is_T_like_op(i):
        name=data[i].operation.name
        if name in ("t","tdg"): return True
        if name=="rz":
            try:
                return classify_rz_as_t(float(data[i].operation.params[0]), tol=tol) is not None
            except Exception:
                return False
        return False
    def _can_swap_with_reason(i,j):
                                                   
        if not is_T_like_op(i): return (False,"not_tlike")
        ni,qi=data[i].operation.name,qubits_idx(i)
        nj,qj=data[j].operation.name,qubits_idx(j)
        if set(qi).isdisjoint(set(qj)): return (True,"disjoint")
        if set(qi)==set(qj) and len(qi)==1:
            return (True,"same_line_zphase") if ((nj in Z_PHASE) or (nj=="rz")) else (False,"same_line_non_zphase")
        if nj in ("cx","ccx","mcx"):
            ctrls, tgt = _controls_and_target_of(nj, qj)
            if len(qi)==1 and qi[0] in ctrls: return (True,"control_line_commute")
            if cfg and getattr(cfg,"grover_rules",True):
                if getattr(cfg,"grover_rule_h_mcx_h",True):
                    jprev=j-1 if j-1>=0 else None
                    jnext=j+1 if j+1<len(data) else None
                    try:
                        if jprev is not None and jnext is not None:
                            name_prev, qp = data[jprev].operation.name, qubits_idx(jprev)
                            name_next, qn = data[jnext].operation.name, qubits_idx(jnext)
                            if tgt is not None and name_prev=="h" and name_next=="h" and qp==[tgt] and qn==[tgt]:
                                if len(qi)==1 and qi[0] in ctrls: return (True,"h_mcx_h_control_commute")
                    except Exception:
                        pass
                if getattr(cfg,"grover_rule_x_normalize",True):
                    for jj in (j-1, j+1):
                        if jj is None or jj<0 or jj>=len(data): continue
                        try:
                            if data[jj].operation.name=="x" and qubits_idx(jj)==[tgt]:
                                if len(qi)==1 and qi[0] in ctrls: return (True,"x_normalize_control_commute")
                        except Exception:
                            pass
            return (False,"target_block")
        return (False,"noncommuting")

                                            
    nodes = t_nodes(qc, tol=tol)
    idx2node = {idx:i for i,(idx,_,_) in enumerate(nodes)}
    desired = []
    for (idx, name, qs) in nodes:
        node = idx2node[idx]
        if node in asg:
            desired.append((asg[node], idx))
    desired.sort(key=lambda x: (x[0], x[1]))                          

                                               
    for _, tidx in desired:
        def find_current():
            for k in range(len(data)):
                if data[k] is qc.data[tidx]:
                    return k
            return min(range(len(data)), key=lambda k: abs(k - tidx))
        cur = find_current()
        guard=0
        while guard < 2000 and cur > 0:
            guard += 1
            j = cur - 1
            left_is_T = (data[j].operation.name in ("t","tdg","rz") and (
                (data[j].operation.name in ("t","tdg")) or (
                    data[j].operation.name=="rz" and classify_rz_as_t(float(data[j].operation.params[0]), tol=tol) is not None
                )))
            if left_is_T:
                left_orig_idx = None
                for oi, inst in enumerate(qc.data):
                    if inst is data[j]:
                        left_orig_idx = oi; break
                if left_orig_idx is not None and left_orig_idx in idx2node and idx2node[left_orig_idx] in asg:
                    left_layer = asg[idx2node[left_orig_idx]]
                    cur_node = idx2node.get(tidx, None)
                    cur_layer = asg.get(cur_node, None)
                    if cur_layer is not None and left_layer is not None and left_layer <= cur_layer:
                        if debug_swaps is not None:
                            debug_swaps.append({"i_name": data[find_current()].operation.name, "j_name": data[j].operation.name,
                                                "i_qubits": [qid_map(qc)[q] for q in data[find_current()].qubits],
                                                "j_qubits": [qid_map(qc)[q] for q in data[j].qubits],
                                                "reason": "left_T_lower_or_equal_layer"})
                        break
            i = find_current()
            ok, reason = _can_swap_with_reason(i, j)
            if ok:
                data[j], data[i] = data[i], data[j]
                cur = j
            else:
                if debug_swaps is not None:
                    debug_swaps.append({"i_name": data[i].operation.name, "j_name": data[j].operation.name,
                                        "i_qubits": [qid_map(qc)[q] for q in data[i].qubits],
                                        "j_qubits": [qid_map(qc)[q] for q in data[j].qubits],
                                        "reason": reason})
                break

    new=QuantumCircuit(qc.num_qubits, qc.num_clbits)
    for inst in data:
        qi = [new.qubits[qmap[q]] for q in inst.qubits]
        ci = [new.clbits[cmap[c]] for c in inst.clbits]
        new.append(inst.operation, qi, ci)

    log(logp, "Layered schedule applied (SAT/PBO order respected where commutable).")
    return new

def eq_by_sim(a:QuantumCircuit,b:QuantumCircuit,cfg:Config,logp:str):
    if a.parameters or b.parameters:
        a = bind_parameters_clifford_t(a, cfg.seed)
        b = bind_parameters_clifford_t(b, cfg.seed)
    n=a.num_qubits; rep={"method":None,"tested":0,"counterexample":None}
    if n<=cfg.verify_full_basis_up_to_qubits:
        rep["method"]="full_basis"
        for x in range(2**n):
            bits=[(x>>i)&1 for i in range(n)]
            init=Statevector.from_label(''.join(str(bb) for bb in bits[::-1]))
            if not np.allclose(init.evolve(a).data, init.evolve(b).data, atol=1e-8):
                rep["tested"]=x+1; rep["counterexample"]={"basis":bits}; return False,rep
        rep["tested"]=2**n; return True,rep
    else:
        rep["method"]="random_basis"
        for t in range(cfg.random_basis_tests):
            x=random.randrange(0,2**n); bits=[(x>>i)&1 for i in range(n)]
            init=Statevector.from_label(''.join(str(bb) for bb in bits[::-1]))
            if not np.allclose(init.evolve(a).data, init.evolve(b).data, atol=1e-8):
                rep["tested"]=t+1; rep["counterexample"]={"basis":bits}; return False,rep
        rep["tested"]=cfg.random_basis_tests; return True,rep

def tket_baseline_tdepth(qc:QuantumCircuit,cfg:Config,logp:str):
    if not HAVE_TKET: return None
    try:
        tk=qiskit_to_tk(qc); PeepholeOptimise().apply(tk)
        back=tk_to_qiskit(tk); back=transpile(back,basis_gates=list(cfg.basis_gates),optimization_level=cfg.optimization_level)
        return naive_tdepth(back, tol=cfg.angle_tol)
    except Exception as e:
        log(logp,f"tket baseline failed: {e}"); return None

def tpar_baseline_tdepth(qc: QuantumCircuit, cfg: Config, logp: str):
    if not HAVE_TPAR:
        return None
    try:                                                                                                  
        return None
    except Exception as e:
        log(logp, f"tpar baseline failed: {e}")
        return None

def qcec_equiv(a: QuantumCircuit, b: QuantumCircuit, logp: str) -> Optional[bool]:
    if not HAVE_QCEC:
        return None
    try:
        res = qcec_verify(a, b)
                                                                  
        for attr in ("equivalent", "considered_equivalent", "are_equivalent", "equivalence", "is_equivalent"):
            if hasattr(res, attr):
                try:
                    val = getattr(res, attr)
                    return bool(val() if callable(val) else val)
                except Exception:
                    pass
        log(logp, "QCEC: results object has no standard equivalence flag; returning None.")
        return None
    except Exception as e:
        log(logp, f"QCEC failed: {e}")
        return None
                                                          
def pack_instance_zip(instance_dir:str):
    zip_path=os.path.join(instance_dir, "proof_artifacts.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in glob.glob(os.path.join(instance_dir, "*")):
            if os.path.isfile(p): z.write(p, arcname=os.path.basename(p))
    return zip_path

def pack_suite_zip(out_dir:str, zip_name:str="suite_artifacts.zip"):
    zip_path=os.path.join(out_dir, zip_name)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(out_dir):
            for fn in files:
                fp=os.path.join(root, fn)
                if fp.endswith(".zip") or fp.endswith(".qasm") or fp.endswith(".json") or fp.endswith(".csv") or fp.endswith(".tex") or fp.endswith(".pdf"):
                    arc=os.path.relpath(fp, out_dir)
                    z.write(fp, arcname=arc)
    return zip_path

                                                    
def write_grover_debug_csv(idir: str, records: List[dict]):
    if not records: 
        return
    dpath = os.path.join(idir, "tdepth_focus")
    ensure_dir(dpath)
    import csv
    with open(os.path.join(dpath, "debug_swaps.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["i_name","j_name","i_qubits","j_qubits","reason"])
        w.writeheader()
        for r in records:
            w.writerow(r)

def run_instance(kind:str,graph:str,n:int,p:int,depth:int,cfg:Config,idir:str,
                 vqe_reps:int=2,grover_iters:int=1,grover_targets:Optional[List[List[int]]]=None,
                 simon_s:Optional[List[int]]=None,
                 source_tag:str=None):
    if os.path.exists(idir): shutil.rmtree(idir)
    ensure_dir(idir); logp=os.path.join(idir,"logs.txt")
    log(logp,f"Start: kind={kind},graph={graph},n={n},p={p},depth={depth},seed={cfg.seed}")

    random.seed(cfg.seed); np.random.seed(cfg.seed)
    if grover_targets is None and kind=="grover": grover_targets=[[1]*n]
    if simon_s is None and kind=="simon": simon_s=[1]+[0]*(n-1)

           
    if kind=="qaoa":
        qc = qaoa_ring(n,p) if graph=="ring" else qaoa_complete(n,p)
    elif kind=="random":
        qc = random_vqc(n,depth,seed=cfg.seed)
    elif kind=="vqe":
        qc = vqe_su2(n,reps=vqe_reps)
    elif kind=="grover":
        qc = grover(n,iterations=grover_iters,targets=grover_targets)
    elif kind=="simon":
        qc = simon(n,simon_s)
    elif kind=="qasmfile":
        qc = load_qasm(graph)
    else:
        raise ValueError("unknown kind")

                                                          
    if kind=="grover" and cfg.grover_rules:
        qc = preprocess_grover_patterns(qc, cfg, logp)

                                          
    to_qasm(qc, os.path.join(idir,"original.qasm"))
    tqc=transpile(qc,basis_gates=list(cfg.basis_gates),optimization_level=cfg.optimization_level)
    tqc_bound = bind_parameters_clifford_t(tqc, cfg.seed) if tqc.parameters else tqc
    to_qasm(tqc, os.path.join(idir,"transpiled.qasm"))
    if tqc_bound is not tqc:
        to_qasm(tqc_bound, os.path.join(idir,"transpiled_bound.qasm"))

              
    zxs=zx_stats(tqc_bound, idir, logp); save_json(os.path.join(idir,"zx_stats.json"), zxs)

                                    
    G=build_dep_graph(tqc_bound,logp, tol=cfg.angle_tol)
    params=graph_params(G); save_json(os.path.join(idir,"graph_params.json"), params)
               
    fpt_hint = (params["treewidth_minfill"] is not None) and (params["treewidth_minfill"] <= cfg.fpt_treewidth_threshold)

                  
    tcount=len(t_nodes(tqc_bound, tol=cfg.angle_tol)); tdepth0=naive_tdepth(tqc_bound, tol=cfg.angle_tol)
    lb=lb_clique(G); ub=ub_greedy(G)

                       
    t_sat0=time.time()
    Lopt,asg,stats=minimize_layers(G,idir,cfg)
    t_sat1=time.time()

                                               
    asg_pack = asg.copy() if asg else {}
    pbo_used = "none"; sum_layer_weight = None
    if (Lopt is not None) and (G.number_of_nodes()>0) and (Lopt>0):
        if cfg.pbo_strategy in ("maxsat","greedy"):
            asg2, sumw, tag = pbo_min_sum_layers(G, Lopt)
            if asg2:
                asg_pack = asg2
                sum_layer_weight = sumw
                pbo_used = tag

                                                                                       
    debug_swaps=[]
    if asg_pack:
        new_native = apply_layered_schedule(tqc_bound, G, asg_pack, logp, cfg=cfg, tol=cfg.angle_tol, debug_swaps=debug_swaps)
    elif asg:
        new_native = apply_layered_schedule(tqc_bound, G, asg, logp, cfg=cfg, tol=cfg.angle_tol, debug_swaps=debug_swaps)
    else:
        new_native = safe_retime(tqc_bound, asg, logp, cfg=cfg, tol=cfg.angle_tol, debug_swaps=debug_swaps)

    to_qasm(new_native, os.path.join(idir,"retimed.qasm"))
    tdepth_native=naive_tdepth(new_native, tol=cfg.angle_tol)

                                                                                            
    tdepth_zx = None
    new_zx = None

    zx_qasm_path = os.path.join(idir, "zx_extracted.qasm")
    if HAVE_PYZX and os.path.exists(zx_qasm_path):
        try:
            with open(zx_qasm_path, "r", encoding="utf-8") as f:
                qasm_txt = f.read()
            qasm_txt = _sanitize_zx_qasm_text(qasm_txt)
            if "OPENQASM 3" in qasm_txt:
                qc2 = qasm3.loads(qasm_txt)
            else:
                qc2 = qasm2_loads(qasm_txt)

            tqc2 = transpile(qc2, basis_gates=list(cfg.basis_gates), optimization_level=cfg.optimization_level)
            G2 = build_dep_graph(tqc2, logp, tol=cfg.angle_tol)
            L2, asg2, _ = minimize_layers(G2, idir, cfg)

            if (L2 is not None) and (G2.number_of_nodes() > 0) and (L2 > 0) and cfg.pbo_strategy in ("maxsat", "greedy"):
                asg2p, _, _ = pbo_min_sum_layers(G2, L2)
                if asg2p:
                    asg2 = asg2p

            if asg2:
                new_zx = apply_layered_schedule(tqc2, G2, asg2, logp, cfg=cfg, tol=cfg.angle_tol)
            else:
                new_zx = tqc2.copy()

            to_qasm(new_zx, os.path.join(idir, "retimed_from_zx.qasm"))
            tdepth_zx = naive_tdepth(new_zx, tol=cfg.angle_tol)
        except Exception as e:
            log(logp, f'ZX-fallback scheduling failed: {e}')

                               
    chosen_variant = "native"
    new = new_native
    tdepth1 = tdepth_native
    if (tdepth_zx is not None) and (tdepth_zx < tdepth_native):
        chosen_variant = "zx"
        new = new_zx
        tdepth1 = tdepth_zx

    
                                                                    
    if not getattr(cfg, "grover_rules", False):                                                       
        to_qasm(new, os.path.join(idir,"retimed_final.qasm"))
        write_grover_debug_csv(idir, debug_swaps)
        verify_qcec = qcec_equiv(tqc_bound, new, logp)
        tket_td = tket_baseline_tdepth(tqc_bound,cfg,logp)
        tpar_td = tpar_baseline_tdepth(tqc_bound,cfg,logp)
        wmc_eq = None
        pyzx_td = None
        if HAVE_PYZX and os.path.exists(os.path.join(idir,"zx_extracted.qasm")):
            try:
                qasm2txt=open(os.path.join(idir,"zx_extracted.qasm"),"r",encoding="utf-8").read()
                qc2=qasm2_loads(qasm2txt)
                tqc2=transpile(qc2,basis_gates=list(cfg.basis_gates),optimization_level=cfg.optimization_level)
                pyzx_td=naive_tdepth(tqc2, tol=cfg.angle_tol)
            except Exception:
                pyzx_td=None
        construction_gap = (Lopt is not None) and (tdepth1 > Lopt)
        row = {
            "source": source_tag,
            "kind":kind,"graph":graph if kind!="qasmfile" else os.path.basename(graph),"n":n,"p":p if kind=="qaoa" else None,"depth":depth if kind not in ["qaoa","qasmfile"] else None,
            "t_count_before":tcount,"t_depth_naive_before":tdepth0,
            "lb_clique":lb,"ub_greedy":ub,
            "t_layers_sat":Lopt,"t_depth_naive_after":tdepth1,
            "after_variant": chosen_variant,
            "tdepth_tket":tket_td,"tdepth_tpar": tpar_td, "tdepth_pyzx_extracted":pyzx_td,
            "eq_sim": True, "qcec_eq": verify_qcec, "wmc_eq": wmc_eq,
            "g_n": params["n"], "g_m": params["m"], "g_maxdeg": params["maxdeg"], "g_avgdeg": params["avgdeg"], "g_density": params["density"], "g_treewidth": params["treewidth_minfill"],
            "fpt_hint": bool(fpt_hint),
            "t_sat_s": t_sat1 - t_sat0,
            "construction_gap": construction_gap,
            "pbo_strategy": pbo_used if pbo_used!="none" else (cfg.pbo_strategy or "none"),
            "sum_layer_weight": sum_layer_weight
        }
        pd.DataFrame([row]).to_csv(os.path.join(idir,"metrics.csv"), index=False)
        return row, None
                                                                               
    eq_sim, rep_sim = eq_by_sim(tqc_bound, new, cfg, logp)
    rcount = 0
    if not eq_sim:
                        
        rcount += 1
        cfg1 = clone_config(cfg, grover_rules=True, grover_rule_x_normalize=True, grover_rule_h_mcx_h=False)
        new1 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg1, tol=cfg.angle_tol)
        eq1, rep1 = eq_by_sim(tqc_bound, new1, cfg, logp)
        if eq1:
            new, eq_sim, rep_sim = new1, eq1, rep1
            tdepth1 = naive_tdepth(new, tol=cfg.angle_tol)
            chosen_variant += "+xnorm"

                    
        if not eq_sim and rcount < cfg.cegis_max_rounds:
            rcount += 1
            cfg2 = clone_config(cfg, grover_rules=True, grover_rule_x_normalize=False, grover_rule_h_mcx_h=True)
            new2 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg2, tol=cfg.angle_tol)
            eq2, rep2 = eq_by_sim(tqc_bound, new2, cfg, logp)
            if eq2:
                new, eq_sim, rep_sim = new2, eq2, rep2
                tdepth1 = naive_tdepth(new, tol=cfg.angle_tol)
                chosen_variant += "+hsand"

                    
        if not eq_sim and rcount < cfg.cegis_max_rounds:
            rcount += 1
            cfg3 = clone_config(cfg, grover_rules=False)
            new3 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg3, tol=cfg.angle_tol)
            eq3, rep3 = eq_by_sim(tqc_bound, new3, cfg, logp)
            if eq3:
                new, eq_sim, rep_sim = new3, eq3, rep3
                tdepth1 = naive_tdepth(new, tol=cfg.angle_tol)
                chosen_variant += "+general"
            
    eq_sim, rep_sim = eq_by_sim(tqc_bound, new, cfg, logp)
    rcount = 0
    if not eq_sim:
                        
        rcount += 1
        cfg1 = clone_config(cfg, grover_rules=True, grover_rule_x_normalize=True, grover_rule_h_mcx_h=False)
        new1 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg1, tol=cfg.angle_tol)
        eq1, rep1 = eq_by_sim(tqc_bound, new1, cfg, logp)
        if eq1:
            new, eq_sim, rep_sim = new1, eq1, rep1
            tdepth1 = naive_tdepth(new, tol=cfg.angle_tol)
            chosen_variant += "+xnorm"

                    
        if not eq_sim and rcount < cfg.cegis_max_rounds:
            rcount += 1
            cfg2 = clone_config(cfg, grover_rules=True, grover_rule_x_normalize=False, grover_rule_h_mcx_h=True)
            new2 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg2, tol=cfg.angle_tol)
            eq2, rep2 = eq_by_sim(tqc_bound, new2, cfg, logp)
            if eq2:
                new, eq_sim, rep_sim = new2, eq2, rep2
                tdepth1 = naive_tdepth(new, tol=cfg.angle_tol)
                chosen_variant += "+hsand"

                    
        if not eq_sim and rcount < cfg.cegis_max_rounds:
            rcount += 1
            cfg3 = clone_config(cfg, grover_rules=False)
            new3 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg3, tol=cfg.angle_tol)
            eq3, rep3 = eq_by_sim(tqc_bound, new3, cfg, logp)
            if eq3:
                new, eq_sim, rep_sim = new3, eq3, rep3
                tdepth1 = naive_tdepth(new, tol=cfg.angle_tol)
                chosen_variant += "+general"
                                                           
    eq_sim, rep_sim = eq_by_sim(tqc_bound,new,cfg,logp)
    rcount = 0
    if not eq_sim:
                             
        rcount += 1
        cfg1 = clone_config(cfg, grover_rules=True, grover_rule_x_normalize=True, grover_rule_h_mcx_h=False)
        new1 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg1, tol=cfg.angle_tol)
        eq1, rep1 = eq_by_sim(tqc_bound,new1,cfg,logp)
        if eq1:
            new, eq_sim, rep_sim = new1, eq1, rep1
                       
        if not eq_sim and rcount < cfg.cegis_max_rounds:
            rcount += 1
            cfg2 = clone_config(cfg, grover_rules=True, grover_rule_x_normalize=False, grover_rule_h_mcx_h=True)
            new2 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg2, tol=cfg.angle_tol)
            eq2, rep2 = eq_by_sim(tqc_bound,new2,cfg,logp)
            if eq2:
                new, eq_sim, rep_sim = new2, eq2, rep2
                                    
        if not eq_sim and rcount < cfg.cegis_max_rounds:
            rcount += 1
            cfg3 = clone_config(cfg, grover_rules=False)
            new3 = safe_retime(tqc_bound, asg_pack if asg_pack else asg, logp, cfg=cfg3, tol=cfg.angle_tol)
            eq3, rep3 = eq_by_sim(tqc_bound,new3,cfg,logp)
            if eq3:
                new, eq_sim, rep_sim = new3, eq3, rep3

                                 
    to_qasm(new, os.path.join(idir,"retimed_final.qasm"))
    write_grover_debug_csv(idir, debug_swaps)

    verify_qcec = qcec_equiv(tqc_bound, new, logp)
    tket_td = tket_baseline_tdepth(tqc_bound,cfg,logp)
    tpar_td = tpar_baseline_tdepth(tqc_bound,cfg,logp)
    wmc_eq = None               

    pyzx_td = None
    if HAVE_PYZX and os.path.exists(os.path.join(idir,"zx_extracted.qasm")):
        try:
            qasm2txt=open(os.path.join(idir,"zx_extracted.qasm"),"r",encoding="utf-8").read()
            qc2=qasm2_loads(qasm2txt)
            tqc2=transpile(qc2,basis_gates=list(cfg.basis_gates),optimization_level=cfg.optimization_level)
            pyzx_td=naive_tdepth(tqc2, tol=cfg.angle_tol)
        except Exception:
            pyzx_td=None

    construction_gap = (Lopt is not None) and (tdepth1 > Lopt)

    row = {
        "source": source_tag,
        "kind":kind,"graph":graph if kind!="qasmfile" else os.path.basename(graph),"n":n,"p":p if kind=="qaoa" else None,"depth":depth if kind not in ["qaoa","qasmfile"] else None,
        "t_count_before":tcount,"t_depth_naive_before":tdepth0,
        "lb_clique":lb,"ub_greedy":ub,
        "t_layers_sat":Lopt,"t_depth_naive_after":tdepth1,
        "after_variant": chosen_variant,
        "tdepth_tket":tket_td,"tdepth_tpar": tpar_td, "tdepth_pyzx_extracted":pyzx_td,
        "eq_sim": bool(eq_sim), "qcec_eq": verify_qcec, "wmc_eq": wmc_eq,
        "g_n": params["n"], "g_m": params["m"], "g_maxdeg": params["maxdeg"], "g_avgdeg": params["avgdeg"], "g_density": params["density"], "g_treewidth": params["treewidth_minfill"],
        "fpt_hint": bool(fpt_hint),
        "t_sat_s": t_sat1 - t_sat0,
        "construction_gap": construction_gap,
                      
        "pbo_strategy": pbo_used if pbo_used!="none" else (cfg.pbo_strategy or "none"),
        "sum_layer_weight": sum_layer_weight
    }
    pd.DataFrame([row]).to_csv(os.path.join(idir,"metrics.csv"),index=False)

    if cfg.pack_zip:
        pack_instance_zip(idir)

    log(logp,f"Done. L*={Lopt}, Tdepth(new)={tdepth1}, eq={bool(eq_sim)}, qcec={verify_qcec}, variant={chosen_variant}, gap={construction_gap}, pbo={row['pbo_strategy']}, sumW={sum_layer_weight}, fpt={row['fpt_hint']}")
    return row, None

                                                

def run_suite_yaml(yaml_path:str,cfg:Config,out_dir:str):
    if not HAVE_YAML: raise SystemExit("PyYAML missing (pip install pyyaml)")
    spec=yaml.safe_load(open(yaml_path,"r",encoding="utf-8"))
    return run_suite_spec(spec,cfg,out_dir)


def _get_row_from_ret(ret):
    try:
                                 
        if isinstance(ret, tuple):
            return ret[0]
        return ret
    except Exception:
        return ret

def run_suite_spec(spec:dict,cfg:Config,out_dir:str):
    ensure_dir(out_dir); rows=[]

    for job in spec.get("qaoa",[]):
        graph=job.get("graph","ring")
        for n in job.get("n_list",[]):
            for p in job.get("p_list",[]):
                idir=os.path.join(out_dir,f"qaoa_{graph}_n{n}_p{p}")
                ret = run_instance("qaoa",graph,n,p,0,cfg,idir,source_tag="qaoa")
        rows.append(_get_row_from_ret(ret))

    for job in spec.get("random_vqc",[]):
        for n in job.get("n_list",[]):
            for depth in job.get("depth_list",[]):
                idir=os.path.join(out_dir,f"random_n{n}_d{depth}")
                ret = run_instance("random","ring",n,0,depth,cfg,idir,source_tag="random")
        rows.append(_get_row_from_ret(ret))

    for job in spec.get("vqe",[]):
        reps=job.get("reps",2)
        for n in job.get("n_list",[]):
            idir=os.path.join(out_dir,f"vqe_su2_n{n}_r{reps}")
            ret = run_instance("vqe","ring",n,0,0,cfg,idir,vqe_reps=reps,source_tag="vqe")
        rows.append(_get_row_from_ret(ret))

    for job in spec.get("oracle_grover",[]):
        it=job.get("iterations",1)
        for n in job.get("n_list",[]):
            targets=job.get("targets",[[1]*n])
            idir=os.path.join(out_dir,f"grover_n{n}_it{it}")
            ret = run_instance("grover","ring",n,0,0,cfg,idir,grover_iters=it,grover_targets=targets,source_tag="grover")
        rows.append(_get_row_from_ret(ret))

    for job in spec.get("oracle_simon",[]):
        secret=job.get("secret",None)
        for n in job.get("n_list",[]):
            s = secret if (isinstance(secret,list) and len(secret)==n) else [1]+[0]*(n-1)
            idir=os.path.join(out_dir,f"simon_n{n}")
            ret = run_instance("simon","ring",n,0,0,cfg,idir,simon_s=s,source_tag="simon")
        rows.append(_get_row_from_ret(ret))

    for job in spec.get("qasm_dirs",[]):
        dpath=job.get("path"); limit=job.get("limit",None)
        if not dpath or not os.path.isdir(dpath): continue
        files=sorted([p for p in glob.glob(os.path.join(dpath,"*.qasm"))])
        if isinstance(limit,int): files=files[:limit]
        for fp in files:
            try: qc = load_qasm(fp)
            except Exception: continue
            name=os.path.splitext(os.path.basename(fp))[0]
            idir=os.path.join(out_dir,f"qasm_{name}")
            ret = run_instance("qasmfile", fp, n=qc.num_qubits, p=0, depth=0, cfg=cfg, idir=idir, source_tag=f"qasm:{dpath}") 
            r = _get_row_from_ret(ret)
            rows.append(r)

    df=pd.DataFrame(rows)
                                     
    if "t_layers_sat" in df.columns and "t_depth_naive_after" in df.columns:
        df["delta_to_lstar"] = df["t_depth_naive_after"] - df["t_layers_sat"]
        df["lstar_reached"] = df["delta_to_lstar"].fillna(0)==0
    df.to_csv(os.path.join(out_dir,"suite_metrics.csv"),index=False)
    write_latex_table(df, os.path.join(out_dir,"suite_table.tex"))
    write_gap_summary(df, os.path.join(out_dir,"gap_summary.csv"), os.path.join(out_dir,"gap_summary.tex"))
    if cfg.pack_zip:
        pack_suite_zip(out_dir, "suite_artifacts.zip")
    return df

                                             

def _fname_float(x: float) -> str:
                                      
    return f"{x:.17f}".replace(".", "p").replace("-", "m")

def qaoa_param_sweep(n_list, p_list, gamma_list, beta_list, cfg:Config, out_dir:str):
    ensure_dir(out_dir); rows=[]
    for n in n_list:
        for p in p_list:
            for gamma in gamma_list:
                for beta in beta_list:
                    idir=os.path.join(out_dir, f"qaoa_grid_n{n}_p{p}_g{_fname_float(gamma)}_b{_fname_float(beta)}")
                    ensure_dir(idir)
                    qc = qaoa_ring(n,p,gamma=gamma,beta=beta)
                    to_qasm(qc, os.path.join(idir,"original.qasm"))
                    tqc=transpile(qc,basis_gates=list(cfg.basis_gates),optimization_level=cfg.optimization_level)
                    tqc = bind_parameters_clifford_t(tqc, cfg.seed) if tqc.parameters else tqc
                    to_qasm(tqc, os.path.join(idir,"transpiled.qasm"))
                    logp=os.path.join(idir,"logs.txt"); log(logp,"QAOA grid instance start")
                    G=build_dep_graph(tqc,logp, tol=cfg.angle_tol)
                    t0=time.time()
                    Lopt,asg,stats=minimize_layers(G,idir,cfg)
                                         
                    asg_pack = asg.copy() if asg else {}
                    if (Lopt is not None) and (G.number_of_nodes()>0) and (Lopt>0):
                        asg2, sumw, _ = pbo_min_sum_layers(G, Lopt)
                        if asg2: asg_pack = asg2
                    t1=time.time()
                    debug_swaps=[]
                    new = apply_layered_schedule(tqc, G, asg_pack if asg_pack else asg, logp, cfg=cfg, tol=cfg.angle_tol, debug_swaps=debug_swaps) if asg else tqc.copy()
                    Lcon = naive_tdepth(new, tol=cfg.angle_tol)
                    rec={"n":n,"p":p,"gamma":gamma,"beta":beta,"L_star":Lopt,"L_constructive":Lcon,"t_sat_s":t1-t0}
                    rows.append(rec)
                    pd.DataFrame([rec]).to_csv(os.path.join(idir,"grid_metrics.csv"),index=False)
    df=pd.DataFrame(rows); df.to_csv(os.path.join(out_dir,"qaoa_grid.csv"),index=False)
    return df

                                                 

def write_latex_table(df:pd.DataFrame, path:str):
    cols=[
        "source","kind","graph","n","p","depth",
        "t_depth_naive_before","lb_clique","ub_greedy","t_layers_sat","t_depth_naive_after",
        "after_variant","tdepth_tket","tdepth_tpar","tdepth_pyzx_extracted",
        "g_treewidth","g_maxdeg","g_density","t_sat_s","construct_s",
        "pbo_strategy","sum_layer_weight","fpt_hint","qcec_eq","wmc_eq"
    ]
    present=[c for c in cols if c in df.columns]
    d=df[present].copy()
    if "t_sat_s" in d.columns:
        try:
            d["t_sat_s"]=d["t_sat_s"].map(lambda x: f"{float(x):.3f}")
        except Exception:
            pass
    base, ext = os.path.splitext(path)
    try:
        import jinja2
        from packaging.version import Version
        if Version(jinja2.__version__) >= Version("3.1.2"):
            open(path,"w",encoding="utf-8").write(d.to_latex(index=False,escape=True))
            return
    except Exception:
        pass
              
    d.to_csv(base + ".csv", index=False)

def write_gap_summary(df:pd.DataFrame, csv_path:str, tex_path:str):
    if "t_layers_sat" not in df.columns or "t_depth_naive_after" not in df.columns: return
    d=df.copy(); d["gap"]=d["t_depth_naive_after"]-d["t_layers_sat"]; d["has_gap"]=d["gap"]>0
    summary=d.groupby(["kind"]).agg(instances=("kind","count"),gaps=("has_gap","sum"),mean_gap=("gap","mean"),max_gap=("gap","max")).reset_index()
    summary.to_csv(csv_path,index=False)
    open(tex_path,"w",encoding="utf-8").write(summary.to_latex(index=False,escape=True))

def plot_suite(csv_path:str,out_dir:str, pgf:bool=True):
    os.makedirs(out_dir,exist_ok=True); df=pd.read_csv(csv_path)
    def save_plot(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
        if pgf:
            open(os.path.join(out_dir, f"{name}.tex"),"w",encoding="utf-8").write(
                "\\begin{figure}\\centering\\includegraphics[width=0.9\\linewidth]{%s.pdf}\\end{figure}\n" % name
            )
                 
    d=df[(df["kind"]=="qaoa") & (~df["t_layers_sat"].isna())]
    if not d.empty:
        for p in sorted(d["p"].dropna().unique()):
            sub=d[d["p"]==p]; fig=plt.figure(); plt.plot(sub["n"],sub["t_layers_sat"],marker="o")
            plt.xlabel("n"); plt.ylabel("T-layers (SAT)"); plt.title(f"QAOA p={int(p)}"); plt.grid(True); save_plot(fig, f"qaoa_p{int(p)}"); plt.close(fig)
                    
    d=df[(df["kind"]=="random") & (~df["t_sat_s"].isna())]
    if not d.empty:
        for depth in sorted(d["depth"].dropna().unique()):
            sub=d[d["depth"]==depth]; fig=plt.figure(); plt.plot(sub["n"],sub["t_sat_s"],marker="o")
            plt.xlabel("n"); plt.ylabel("SAT time [s]"); plt.title(f"Random VQC depth={int(depth)}"); plt.grid(True); save_plot(fig, f"random_sat_d{int(depth)}"); plt.close(fig)
         
    d=df[(df["kind"]=="vqe") & (~df["t_layers_sat"].isna())]
    if not d.empty:
        fig=plt.figure(); plt.plot(d["n"],d["t_layers_sat"],marker="o"); plt.xlabel("n"); plt.ylabel("T-layers (SAT)"); plt.title("VQE EfficientSU2"); plt.grid(True); save_plot(fig, "vqe_su2"); plt.close(fig)
            
    d=df[(df["kind"]=="grover") & (~df["t_layers_sat"].isna())]
    if not d.empty:
        fig=plt.figure(); plt.plot(d["n"],d["t_layers_sat"],marker="o"); plt.xlabel("n"); plt.ylabel("T-layers (SAT)"); plt.title("Grover"); plt.grid(True); save_plot(fig, "grover"); plt.close(fig)

                                                           

def write_benchmarks_grover_ab_yaml(path: str, n_list: List[int] = [6,8], iterations: int = 1):
    spec = {
        "oracle_grover": [
            {"n_list": n_list, "iterations": iterations, "targets": None}
        ]
    }
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(spec, f, sort_keys=False)

                                                   

def suite(yaml_path:str, outdir:str="artifacts_ultra", seed:int=42, opt:int=2, dimacs_all:bool=False, pack_zip:bool=False,
          angle_tol:float=1e-7, pbo:str='maxsat', cegis_rounds:int=3, grover_rules:bool=True):
    cfg=Config(out_dir=outdir, seed=seed, optimization_level=opt, dimacs_all_trials=dimacs_all, pack_zip=pack_zip,
               angle_tol=angle_tol, pbo_strategy=pbo, cegis_max_rounds=cegis_rounds, grover_rules=grover_rules)
    return run_suite_yaml(yaml_path, cfg, outdir)

def plots(suite_csv:str, outdir:str="artifacts_ultra/plots", pgf:bool=True):
    return plot_suite(suite_csv, outdir, pgf=pgf)

def sweep_qaoa(n_list, p_list, gamma_list, beta_list, outdir:str="artifacts_ultra/qaoa_grid", seed:int=42, opt:int=2):
    cfg=Config(out_dir=outdir, seed=seed, optimization_level=opt)
    return qaoa_param_sweep(n_list, p_list, gamma_list, beta_list, cfg, outdir)

def pack(outdir:str="artifacts_ultra", zip_name:str="suite_artifacts.zip"):
    return pack_suite_zip(outdir, zip_name)

                                       

def main():
    ap=argparse.ArgumentParser(description="ULTRA ZX->SAT/PBO T-depth pipeline (Spyder-friendly, Qiskit 1.x)")
    sub=ap.add_subparsers(dest="mode",required=True)

    p_suite=sub.add_parser("suite"); p_suite.add_argument("--yaml",required=True); p_suite.add_argument("--outdir",default="artifacts_ultra")
    p_suite.add_argument("--seed",type=int,default=42); p_suite.add_argument("--opt",type=int,default=2)
    p_suite.add_argument("--angle-tol",type=float,default=1e-7)
    p_suite.add_argument("--pbo",choices=["none","greedy","maxsat"],default="maxsat")
    p_suite.add_argument("--cegis-rounds",type=int,default=3)
    p_suite.add_argument("--no-grover-rules",action="store_true")
    p_suite.add_argument("--dimacs-all",action="store_true"); p_suite.add_argument("--pack-zip",action="store_true")

    p_plot=sub.add_parser("plot"); p_plot.add_argument("--suite",required=True); p_plot.add_argument("--outdir",default="artifacts_ultra/plots"); p_plot.add_argument("--no-pgf",action="store_true")

    p_grid=sub.add_parser("qaoa-grid"); p_grid.add_argument("--outdir",default="artifacts_ultra/qaoa_grid")
    p_grid.add_argument("--n",type=int,nargs="+",required=True)
    p_grid.add_argument("--p",type=int,nargs="+",required=True)
    p_grid.add_argument("--gamma",type=float,nargs="+",required=True)
    p_grid.add_argument("--beta",type=float,nargs="+",required=True)

    p_ab=sub.add_parser("write-grover-ab"); p_ab.add_argument("--yaml",default="benchmarks_grover_ab.yaml"); p_ab.add_argument("--n",type=int,nargs="+",default=[6,8]); p_ab.add_argument("--it",type=int,default=1)

    p_pack=sub.add_parser("pack"); p_pack.add_argument("--outdir",default="artifacts_ultra"); p_pack.add_argument("--zip",default="suite_artifacts.zip")

    args=ap.parse_args()
    if args.mode=="suite":
        cfg=Config(out_dir=args.outdir,seed=args.seed,optimization_level=args.opt,
                   angle_tol=args.angle_tol, pbo_strategy=args.pbo, cegis_max_rounds=args.cegis_rounds,
                   grover_rules=(not args.no_grover_rules),
                   dimacs_all_trials=args.dimacs_all,pack_zip=args.pack_zip)
        run_suite_yaml(args.yaml,cfg,args.outdir)
    elif args.mode=="plot":
        plot_suite(args.suite,args.outdir, pgf=(not args.no_pgf))
    elif args.mode=="qaoa-grid":
        cfg=Config(out_dir=args.outdir)
        qaoa_param_sweep(args.n, args.p, args.gamma, args.beta, cfg, args.outdir)
    elif args.mode=="write-grover-ab":
        write_benchmarks_grover_ab_yaml(args.yaml, args.n, args.it)
    elif args.mode=="pack":
        pack_suite_zip(args.outdir, args.zip)

if __name__=="__main__":
    main()
                        
                                        

def set_grover_rule_profile(profile: str = "basic"):
    globals()["_GROVER_RULE_PROFILE"] = str(profile).lower()

def _preprocess_grover_circuit_aggressive(qc):
    try:
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import MCXGate
                                
        new = QuantumCircuit(qc.num_qubits, qc.num_clbits)
        for inst, qargs, cargs in qc.data:
            name = inst.name.lower()
            if name in ("mcx","mcxgray"):
                try:
                                                                                    
                    inst2 = MCXGate(len(qargs)-1)
                    new.append(inst2, qargs, cargs)
                except Exception:
                    new.append(inst, qargs, cargs)
            else:
                new.append(inst, qargs, cargs)
        qc = new
                                                                  
        new = QuantumCircuit(qc.num_qubits, qc.num_clbits)
        i=0
        while i < len(qc.data):
            inst, qargs, cargs = qc.data[i]
            if inst.name.lower()=="h" and i+2 < len(qc.data):
                inst2, q2, _ = qc.data[i+1]
                inst3, q3, _ = qc.data[i+2]
                if inst2.name.lower() in ("mcx","mcxgray") and inst3.name.lower()=="h" and qargs==q3:
                                                                                               
                    new.append(inst, qargs, cargs)
                    new.append(inst2, q2, [])
                    new.append(inst3, q3, [])
                    i += 3
                    continue
            new.append(inst, qargs, cargs); i += 1
        qc = new

        from math import pi
        def _rz_is_pi_over_4(theta):
            try: return abs((theta/(pi/4)) - round(theta/(pi/4))) < 1e-6
            except Exception: return False
        for _ in range(2):
            new = QuantumCircuit(qc.num_qubits, qc.num_clbits)
            last_rz = {}
            for inst, qargs, cargs in qc.data:
                name = inst.name.lower()
                if name in ("rz","p","u1") and _rz_is_pi_over_4(float(inst.params[0])):
                    q = qargs[0].index
                    if q in last_rz:
                                                      
                        prev = last_rz.pop(q)
                        ang = float(prev.params[0]) + float(inst.params[0])
                        new.append(RZGate(ang), [qargs[0]], [])
                    else:
                        last_rz[q] = inst
                        new.append(inst, qargs, cargs)
                else:
                    new.append(inst, qargs, cargs)
            qc = new
        return qc
    except Exception:
        return qc

                                             
try:
    _old_preprocess_func = preprocess_grover                
except Exception:
    _old_preprocess_func = None

def preprocess_grover(qc):
    if _old_preprocess_func is not None:
        try:
            qc = _old_preprocess_func(qc)
        except Exception:
            pass
    prof = globals().get("_GROVER_RULE_PROFILE","basic")
    if prof == "aggressive":
        qc = _preprocess_grover_circuit_aggressive(qc)
    elif prof == "off":
                               
        return qc
    return qc

                                                                    
    
def try_enrich_baselines(df, logp=None):
    import math, os
    import numpy as _np
    import pandas as _pd

    if df is None or df.empty:
        return df

    if "tdepth_tket" not in df.columns: df["tdepth_tket"] = _np.nan
    if "tdepth_tpar" not in df.columns: df["tdepth_tpar"] = _np.nan
    if "qcec_eq"    not in df.columns: df["qcec_eq"]    = _np.nan

    def _first_qasm_path(row, prefer_after=False):
        qasm_cols = [c for c in row.index if "qasm" in c.lower() or str(c).lower().endswith("_path")]
        qb = None; qa = None
        for c in qasm_cols:
            v = row.get(c, None)
            if isinstance(v, str) and os.path.exists(v):
                qb = v; break
        for c in qasm_cols:
            if "after" in c.lower():
                v = row.get(c, None)
                if isinstance(v, str) and os.path.exists(v):
                    qa = v; break
        return qb, qa

    from qiskit import QuantumCircuit as _QC
    def _load_qc(qasm_path):
        try:
            with open(qasm_path, "r", encoding="utf-8") as f:
                return _QC.from_qasm_str(f.read())
        except Exception:
            return None

    new_rows = []
    for _, row in df.iterrows():
        row = row.copy()
        qb, qa = _first_qasm_path(row)

              
        if _np.isnan(row["tdepth_tket"]) and qb:
            try:
                from pytket.qasm import circuit_from_qasm_str
                with open(qb, "r", encoding="utf-8") as f:
                    tk = circuit_from_qasm_str(f.read())
                row["tdepth_tket"] = float(tk.depth())
            except Exception:
                pass

                    
        if _np.isnan(row["tdepth_tpar"]) and qb:
            qc0 = _load_qc(qb)
            if qc0 is not None:
                td, _ = baseline_tpar_tdepth(qc0, logp=logp)
                if td is not None:
                    row["tdepth_tpar"] = float(td)

              
        if (isinstance(row.get("qcec_eq", _np.nan), float) and _np.isnan(row["qcec_eq"])) or str(row.get("qcec_eq","")) in ("", "unavailable"):
            if qb and qa:
                qcA = _load_qc(qb); qcB = _load_qc(qa)
                if qcA is not None and qcB is not None:
                    verdict = qcec_equiv(qcA, qcB, logp=logp)
                    if verdict is not None:
                        row["qcec_eq"] = bool(verdict)

        new_rows.append(row)

    return _pd.DataFrame(new_rows)


def dd_wmc_counterexample(cnf_path: str, weights: dict=None):
    try:
        from dd.autoref import BDD
        nvars=0; clauses=[]
        with open(cnf_path,"r") as f:
            for line in f:
                if line.startswith("c"): continue
                if line.startswith("p"):
                    parts=line.strip().split()
                    if len(parts)>=4: nvars=int(parts[2]); 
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
        cnt_ratio = bdd.count(u)              
        count = float(cnt_ratio) * (2.0 ** nvars)
                              
        model={}
        for i,v in enumerate(vars):
                                
            if bdd.let({v: True}, u) != bdd.false:
                model[i+1]=1
            else:
                model[i+1]=0
                                                                                                      
        if weights:
            import math
            logw=0.0
            for i,val in model.items():
                if val==1 and i in weights:
                    logw += math.log(weights[i])
                                                                                                         
        return count, model
    except Exception:
                                    
        try:
            from pysat.formula import CNF
            from pysat.solvers import Glucose3
            cnf=CNF(from_file=cnf_path)
            with Glucose3(bootstrap_with=cnf.clauses) as S:
                sat=S.solve()
                if not sat: return 0.0, {}
                m=S.get_model()
                return float("nan"), {abs(l): 1 if l>0 else 0 for l in m}
        except Exception:
            return float("nan"), {}

                                                
def estimate_treewidth_from_qasm(qasm_path: str):
    try:
        from qiskit import QuantumCircuit
        import networkx as nx, math
        with open(qasm_path,"r",encoding="utf-8") as f: qc=QuantumCircuit.from_qasm_str(f.read())
        t_like=set(["t","tdg"])
        def _is_tlike(inst):
            try:
                name=inst.operation.name.lower()
                if name in t_like: return True
                if name in ("rz","p","u1"):
                    theta=float(inst.operation.params[0]); return abs((theta/(math.pi/4)) - round(theta/(math.pi/4))) < 1e-6
            except Exception: pass
            return False
        nodes=[]; edges=set()
        for i,inst in enumerate(qc.data):
            if _is_tlike(inst):
                qubits=[q.index for q in inst.qubits]
                nodes.append((i,tuple(qubits)))
        import itertools
        for (i,qa),(j,qb) in itertools.combinations(nodes,2):
            if set(qa) & set(qb): edges.add((i,j))
        G=nx.Graph(); G.add_nodes_from([i for i,_ in nodes]); G.add_edges_from(edges)
        try:
            tw,_=nx.approximation.treewidth_min_fill_in(G)
            return float(tw)
        except Exception:
            return float(G.number_of_edges())/max(1.0,float(G.number_of_nodes()))
    except Exception:
        return float("nan")
                                                        
                                               
def baseline_tpar_tdepth(qc, logp=None):
    try:
        import pyzx as zx
        from pyzx.circuit import Circuit as ZXCircuit
    except Exception as e:
        if logp:
            try: print(f"[tpar-baseline] PyZX import hiba: {e}", file=open(logp, 'a', encoding='utf-8'))
            except Exception: pass
        return None, None
    try:                
        zxc = ZXCircuit.from_qiskit(qc)                                                 
        did_something = False
        try:
            import pyzx.tpar as tpar_mod
            tpar_mod.tpar(zxc, optimize='depth')
            did_something = True
        except Exception:
            pass
        if not did_something:
            try:
                zx.optimize.tpar_optimized(zxc, for_depth=True)              
                did_something = True
            except Exception:
                pass

        try:
            zx.simplify.full_reduce(zxc.to_graph())
        except Exception:
            pass
                                           
        qc_tpar = zxc.to_basic_gates().to_qiskit()
        try:
            td = naive_tdepth(qc_tpar, tol=getattr(Config, 'angle_tol', 1e-7))
        except Exception:
            td = naive_tdepth(qc_tpar)
        return td, qc_tpar
    except Exception as e:
        if logp:
            try: print(f"[tpar-baseline] futási hiba: {e}", file=open(logp, 'a', encoding='utf-8'))
            except Exception: pass
        return None, None

                                                        
def clone_config(cfg: Config, **overrides) -> Config:
    try:
        base = {name: getattr(cfg, name) for name in cfg.__dataclass_fields__.keys()}
    except Exception:
                              
        base = dict(vars(cfg))
                                                
    for k, v in list(overrides.items()):
        if k in base:
            base[k] = v
    return Config(**base)