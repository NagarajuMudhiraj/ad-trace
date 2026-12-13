"""
scripts/extract_multimodal_v4_features.py
AD-TRACE v4.0 Multi-Omics Feature Extractor.

Extracts zero-leakage, cached multi-modal features for Alzheimer's Disease (AD)
protein classification, integrating AD-specific PTM/cleavage motifs, sliding-window
amyloidogenic extremes, 4-pathway STRING interactome hubs, AlphaFold2 3D geometry/pLDDT,
GTEx AD-vulnerable brain-region transcriptomics, and GO/InterPro annotations.

Outputs (saved under data/modeling/v4_features/):
- train_v4_features.npz / val_v4_features.npz (and optionally test_v4_features.npz)
- feature_schema_v4.json
"""

import os
import re
import json
import math
import time
import argparse
import urllib.request
import urllib.parse
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED = os.path.join(WORKSPACE, "data", "processed")
DATA_MODELING = os.path.join(WORKSPACE, "data", "modeling")
CACHE_DIR = os.path.join(WORKSPACE, "data", "interim", "v4_cache")
AF_CACHE_DIR = os.path.join(CACHE_DIR, "alphafold")
GTEX_CACHE_DIR = os.path.join(CACHE_DIR, "gtex")
UNIPROT_CACHE_DIR = os.path.join(CACHE_DIR, "uniprot")
OUT_DIR = os.path.join(DATA_MODELING, "v4_features")

os.makedirs(AF_CACHE_DIR, exist_ok=True)
os.makedirs(GTEX_CACHE_DIR, exist_ok=True)
os.makedirs(UNIPROT_CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

STD_AA = "ACDEFGHIKLMNPQRSTVWY"

HUMAN_CODON_GC = {
    'A': 0.70, 'C': 0.65, 'D': 0.45, 'E': 0.50, 'F': 0.35,
    'G': 0.75, 'H': 0.45, 'I': 0.30, 'K': 0.30, 'L': 0.45,
    'M': 0.40, 'N': 0.35, 'P': 0.75, 'Q': 0.55, 'R': 0.65,
    'S': 0.55, 'T': 0.50, 'V': 0.60, 'W': 0.60, 'Y': 0.35,
}

HYDROPATHY = {
    'A': 1.8, 'C': 2.5, 'D': -3.5, 'E': -3.5, 'F': 2.8,
    'G': -0.4, 'H': -3.2, 'I': 4.5, 'K': -3.9, 'L': 3.8,
    'M': 1.9, 'N': -3.5, 'P': -1.6, 'Q': -3.5, 'R': -4.5,
    'S': -0.8, 'T': -0.7, 'V': 4.2, 'W': -0.9, 'Y': -1.3,
}

BETA_PROPENSITY = {
    'V': 1.70, 'I': 1.60, 'Y': 1.47, 'F': 1.38, 'W': 1.37,
    'L': 1.30, 'T': 1.19, 'C': 1.19, 'Q': 1.10, 'M': 1.05,
    'R': 0.93, 'N': 0.89, 'H': 0.87, 'A': 0.83, 'S': 0.75,
    'G': 0.75, 'K': 0.74, 'P': 0.55, 'D': 0.54, 'E': 0.37,
}

# 4-Pathway AD Seed Hubs for STRING Interactome (16 seeds + 4 pathway maxes = 20-d)
AD_PATHWAY_SEEDS = {
    "amyloid": ["APP", "PSEN1", "PSEN2", "BACE1", "ADAM10"],
    "tau": ["MAPT", "GSK3B", "CDK5"],
    "lipid": ["APOE", "CLU", "SORL1", "ABCA7", "BIN1", "PICALM"],
    "microglia": ["TREM2", "TYROBP"],
}
ALL_SEEDS = [s for group in AD_PATHWAY_SEEDS.values() for s in group]

GTEX_TISSUES = [
    "Brain_Hippocampus",
    "Brain_Frontal_Cortex_BA9",
    "Brain_Anterior_cingulate_cortex_BA24",
    "Brain_Amygdala",
    "Brain_Cerebellum",
]


def extract_sequence_motif_features(seq: str) -> list:
    """
    40-d purely sequence-derived AD-specific features:
    - 20 AAC frequencies
    - 8 DNA/biophysical descriptors (GC, CpG, purine, cds_len_log, net_charge, aliphatic, aromatic, gravy)
    - 6 AD PTM & cleavage motifs (SP/TP, DxxD caspase, NxST glyco, dibasic, QN prion-like, GxxxG TM)
    - 6 sliding-window extremes & metal-binding (max/min 15-aa hydro, max |charge|, max beta-sheet, Cys, His)
    """
    n = len(seq)
    if n == 0:
        return [0.0] * 40

    aac = [seq.count(a) / n for a in STD_AA]

    gc_exp = float(np.mean([HUMAN_CODON_GC.get(a, 0.5) for a in seq]))
    cpg_proxy = float(sum(seq.count(a) for a in "RPA") / n)
    purine = float(sum(seq.count(a) for a in "AGKR") / n)
    cds_len_log = float(np.log1p(n * 3))

    net_charge = float((seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")) / n)
    aliphatic = float((seq.count("I") + seq.count("L") + seq.count("V")) / n)
    aromatic = float((seq.count("F") + seq.count("W") + seq.count("Y")) / n)
    gravy = float(np.mean([HYDROPATHY.get(a, 0.0) for a in seq]))

    # AD PTM & Proteolytic Cleavage Motifs
    sp_tp = float((seq.count("SP") + seq.count("TP")) / n)
    dxxd = float(len(re.findall(r"D..D", seq)) / n)
    nxst = float(len(re.findall(r"N[^P][ST]", seq)) / n)
    dibasic = float((seq.count("KR") + seq.count("RR") + seq.count("RK") + seq.count("KK")) / n)
    qn_rich = float((seq.count("Q") + seq.count("N")) / n)
    gxxxg = float(len(re.findall(r"G...G", seq)) / n)

    # Sliding-window (15-aa) local extremes for transmembrane / amyloidogenic cores
    w = min(15, n)
    hydros = np.array([HYDROPATHY.get(a, 0.0) for a in seq], dtype=np.float32)
    charges = np.array([1.0 if a in "KR" else (-1.0 if a in "DE" else 0.0) for a in seq], dtype=np.float32)
    betas = np.array([BETA_PROPENSITY.get(a, 1.0) for a in seq], dtype=np.float32)

    kernel = np.ones(w, dtype=np.float32) / w
    win_hydro = np.convolve(hydros, kernel, mode="valid")
    win_charge = np.convolve(charges, kernel, mode="valid")
    win_beta = np.convolve(betas, kernel, mode="valid")

    max_win_hydro = float(np.max(win_hydro))
    min_win_hydro = float(np.min(win_hydro))
    max_win_abs_charge = float(np.max(np.abs(win_charge)))
    max_win_beta = float(np.max(win_beta))
    cys_density = float(seq.count("C") / n)
    his_density = float(seq.count("H") / n)

    return (
        aac
        + [gc_exp, cpg_proxy, purine, cds_len_log, net_charge, aliphatic, aromatic, gravy]
        + [sp_tp, dxxd, nxst, dibasic, qn_rich, gxxxg]
        + [max_win_hydro, min_win_hydro, max_win_abs_charge, max_win_beta, cys_density, his_density]
    )


BOMAN_SCALE = {
    'L': -4.92, 'I': -4.92, 'V': -4.04, 'F': -2.98, 'M': -2.35, 'W': -2.33,
    'A': -1.81, 'C': -1.28, 'G': -0.94, 'Y': 0.14, 'T': 2.57, 'S': 3.40,
    'H': 4.66, 'Q': 5.54, 'K': 5.55, 'N': 6.64, 'E': 6.81, 'D': 8.72,
    'R': 14.92, 'P': 0.0,
}


def extract_extended_biophysics(seq: str) -> list:
    """
    12-d Extended Sequence Biophysics via BioPython ProtParam:
    [mw_log, pI, instability_index, helix_frac, turn_frac, sheet_frac,
     molar_ext_red_log, molar_ext_ox_log, flex_mean, boman_index,
     charge_ph7_4_norm, tiny_aa_frac]
    """
    n = len(seq)
    if n == 0:
        return [0.0] * 12
    clean = "".join(c for c in seq if c in STD_AA)
    if not clean:
        return [0.0] * 12
    pa = ProteinAnalysis(clean)
    mw_log = float(np.log1p(pa.molecular_weight()))
    pi_val = float(pa.isoelectric_point())
    instab = float(pa.instability_index())
    helix, turn, sheet = pa.secondary_structure_fraction()
    ext_red, ext_ox = pa.molar_extinction_coefficient()
    flex_list = pa.flexibility()
    flex_mean = float(np.mean(flex_list)) if flex_list else 1.0
    boman = float(np.mean([BOMAN_SCALE.get(a, 0.0) for a in clean]))
    charge_74 = float(pa.charge_at_pH(7.4) / len(clean))
    tiny_frac = float(sum(clean.count(a) for a in "ACGST") / len(clean))
    return [
        mw_log, pi_val, instab, float(helix), float(turn), float(sheet),
        float(np.log1p(ext_red)), float(np.log1p(ext_ox)),
        flex_mean, boman, charge_74, tiny_frac
    ]


SUBCELL_KEYS = [
    ["synap", "postsynap", "presynap"],
    ["endosom"],
    ["lysosom"],
    ["mitochondri"],
    ["endoplasmic reticulum"],
    ["golgi"],
    ["cell membrane", "plasma membrane"],
    ["secreted", "extracellular"],
    ["nucleus", "nuclear"],
    ["cytoplasm", "cytosol"],
]

PATHWAY_KEYS = [
    ["amyloid", "secretase"],
    ["microtubule", "tau"],
    ["microgli", "innate immun", "phagocyt"],
    ["lipid", "cholesterol", "lipoprotein"],
    ["autophag"],
    ["oxidative stress", "reactive oxygen"],
    ["apoptot", "apoptosis"],
    ["synaptic vesicle", "neurotransmitter"],
    ["ubiquitin", "proteasom"],
    ["calcium"],
    ["blood-brain", "endothelial", "transporter"],
    ["proteolys", "peptidase", "protease"],
]

DOMAIN_KEYS = [
    "ig-like", "kinase", "ldl-receptor", "egf-like", "kunitz",
    "wd40", "zinc finger", "sh3", "coiled", "disordered",
]


def _parse_mygene_entry(entry: dict) -> dict:
    go = entry.get("go", {}) or {}
    cc_list = go.get("CC", [])
    bp_list = go.get("BP", [])
    mf_list = go.get("MF", [])
    if isinstance(cc_list, dict):
        cc_list = [cc_list]
    if isinstance(bp_list, dict):
        bp_list = [bp_list]
    if isinstance(mf_list, dict):
        mf_list = [mf_list]

    sub_blob = " ".join(str(x.get("term", "")).lower() for x in cc_list)
    path_blob = " ".join(str(x.get("term", "")).lower() for x in (bp_list + mf_list + cc_list))

    ip_list = entry.get("interpro", []) or []
    if isinstance(ip_list, dict):
        ip_list = [ip_list]
    dom_blob = " ".join(str(x.get("desc", "")).lower() for x in ip_list) + " " + path_blob

    subcell = [1.0 if any(k in sub_blob for k in klist) else 0.0 for klist in SUBCELL_KEYS]
    pathway = [1.0 if any(k in path_blob for k in klist) else 0.0 for klist in PATHWAY_KEYS]
    tm_flag = 1.0 if ("transmembrane" in dom_blob or "integral component of membrane" in sub_blob) else 0.0
    sig_flag = 1.0 if ("signal peptide" in dom_blob or "extracellular" in sub_blob) else 0.0
    domain = [tm_flag, sig_flag] + [1.0 if dk in dom_blob else 0.0 for dk in DOMAIN_KEYS]
    return {"subcell": subcell, "pathway": pathway, "domain": domain}


def prefetch_uniprot_batch(accessions: list):
    missing = sorted({
        str(a).strip() for a in accessions
        if isinstance(a, str) and a.strip() and not os.path.exists(os.path.join(UNIPROT_CACHE_DIR, f"{a.strip()}.json"))
    })
    if not missing:
        return
    print(f"  [MyGene/GO+InterPro] Batch-fetching {len(missing)} proteins (500/req)...")
    for i in range(0, len(missing), 500):
        chunk = missing[i:i + 500]
        body = urllib.parse.urlencode({
            "q": ",".join(chunk),
            "scopes": "uniprot.Swiss-Prot",
            "fields": "go,interpro",
            "species": "human",
        }).encode("utf-8")
        try:
            req = urllib.request.Request("https://mygene.info/v3/query", data=body, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                results = json.loads(resp.read().decode("utf-8"))
            seen = set()
            for entry in results:
                acc = entry.get("query")
                if acc and acc not in seen and not entry.get("notfound"):
                    seen.add(acc)
                    parsed = _parse_mygene_entry(entry)
                    with open(os.path.join(UNIPROT_CACHE_DIR, f"{acc}.json"), "w", encoding="utf-8") as f:
                        json.dump(parsed, f)
            for acc in chunk:
                p = os.path.join(UNIPROT_CACHE_DIR, f"{acc}.json")
                if not os.path.exists(p):
                    with open(p, "w", encoding="utf-8") as f:
                        json.dump({"subcell": [0.0]*10, "pathway": [0.0]*12, "domain": [0.0]*12}, f)
        except Exception as e:
            print(f"  [MyGene] Batch chunk {i} warning: {e}")


def fetch_uniprot_biology_features(accession: str) -> tuple:
    if not isinstance(accession, str) or not accession.strip():
        return [0.0] * 10, [0.0] * 12, [0.0] * 12
    acc = accession.strip()
    cache_file = os.path.join(UNIPROT_CACHE_DIR, f"{acc}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d["subcell"], d["pathway"], d["domain"]
    return [0.0] * 10, [0.0] * 12, [0.0] * 12


def fetch_string_scores_cached() -> dict:
    cache_path = os.path.join(CACHE_DIR, "string_ad_v4_scores.json")
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {(k.split("|")[0], k.split("|")[1]): v for k, v in raw.items()}

    print(f"  [STRING] Fetching interactome partners for {len(ALL_SEEDS)} AD pathway hubs...")
    score_map = {}
    url = "https://string-db.org/api/json/interaction_partners"
    params = urllib.parse.urlencode({
        "identifiers": "\n".join(ALL_SEEDS),
        "species": 9606,
        "limit": 5000,
        "caller_identity": "ad_trace_v4_pipeline",
    })
    try:
        req = urllib.request.Request(url + "?" + params, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for d in data:
            gA = d["preferredName_A"].upper()
            gB = d["preferredName_B"].upper()
            s = float(d["score"])
            for seed in ALL_SEEDS:
                if gA == seed:
                    score_map[(gB, seed)] = max(score_map.get((gB, seed), 0.0), s)
                if gB == seed:
                    score_map[(gA, seed)] = max(score_map.get((gA, seed), 0.0), s)
        serializable = {f"{k[0]}|{k[1]}": v for k, v in score_map.items()}
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f)
        print(f"  [STRING] Cached {len(score_map)} edges.")
    except Exception as e:
        print(f"  [STRING] Warning: API fetch failed ({e}); using empty map.")
    return score_map


def extract_string_v4_vector(gene: str, score_map: dict) -> list:
    if not isinstance(gene, str) or not gene.strip():
        return [0.0] * (len(ALL_SEEDS) + 4)
    g = gene.strip().upper()
    # Leave-One-Seed-Out (LOSO) self-masking: zero out self-edges (g == s)
    seed_scores = [0.0 if g == s else score_map.get((g, s), 0.0) for s in ALL_SEEDS]
    pathway_maxes = [
        max([0.0 if g == s else score_map.get((g, s), 0.0) for s in seeds])
        for seeds in AD_PATHWAY_SEEDS.values()
    ]
    return seed_scores + pathway_maxes


def fetch_alphafold_features(accession: str) -> list:
    """
    8-d AlphaFold2 3D geometry & pLDDT confidence features:
    [mean_plddt, std_plddt, idr_frac (<50), high_conf_frac (>=70),
     norm_rg, long_range_contact_density, exposed_hydro_proxy, af_available]
    """
    if not isinstance(accession, str) or not accession.strip():
        return [0.0] * 8
    acc = accession.strip()
    cache_file = os.path.join(AF_CACHE_DIR, f"{acc}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    default_vec = [np.nan] * 7 + [0.0]
    pdb_lines = None
    for attempt in range(3):
        try:
            meta_url = f"https://alphafold.ebi.ac.uk/api/prediction/{acc}"
            req = urllib.request.Request(meta_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
            if not meta or not isinstance(meta, list) or not meta[0].get("pdbUrl"):
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump([0.0] * 8, f)
                return default_vec
            pdb_url = meta[0]["pdbUrl"]
            req_pdb = urllib.request.Request(pdb_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req_pdb, timeout=15) as r2:
                pdb_lines = r2.read().decode("utf-8", errors="ignore").splitlines()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump([0.0] * 8, f)
                return default_vec
            elif e.code in (429, 500, 502, 503):
                time.sleep(1.5 * (attempt + 1))
            else:
                return default_vec
        except Exception:
            time.sleep(0.8 * (attempt + 1))

    if not pdb_lines:
        return default_vec

    try:

        coords = []
        plddts = []
        hydro_flags = []
        hydro_res = {"ILE", "VAL", "LEU", "PHE", "TRP", "MET", "ALA"}
        for line in pdb_lines:
            if line.startswith("ATOM  ") and line[12:16].strip() == "CA":
                resname = line[17:20].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                bfac = float(line[60:66])
                coords.append((x, y, z))
                plddts.append(bfac)
                hydro_flags.append(1.0 if resname in hydro_res else 0.0)

        n_res = len(coords)
        if n_res < 5:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(default_vec, f)
            return default_vec

        coords_arr = np.array(coords, dtype=np.float32)
        plddt_arr = np.array(plddts, dtype=np.float32)
        hydro_arr = np.array(hydro_flags, dtype=np.float32)

        mean_plddt = float(np.mean(plddt_arr) / 100.0)
        std_plddt = float(np.std(plddt_arr) / 100.0)
        idr_frac = float(np.mean(plddt_arr < 50.0))
        high_conf_frac = float(np.mean(plddt_arr >= 70.0))

        center = np.mean(coords_arr, axis=0)
        rg = float(np.sqrt(np.mean(np.sum((coords_arr - center) ** 2, axis=1))))
        norm_rg = float(rg / (n_res ** (1.0 / 3.0)))

        # Subsample if huge (>1200 residues) for O(N^2) distance efficiency
        if n_res > 1200:
            idx = np.linspace(0, n_res - 1, 1200, dtype=int)
            c_sub = coords_arr[idx]
            h_sub = hydro_arr[idx]
        else:
            c_sub = coords_arr
            h_sub = hydro_arr

        diff = c_sub[:, None, :] - c_sub[None, :, :]
        dist2 = np.sum(diff ** 2, axis=-1)
        m = len(c_sub)
        seq_sep = np.abs(np.arange(m)[:, None] - np.arange(m)[None, :])
        long_contacts = (dist2 < 64.0) & (seq_sep >= 12)
        long_range_density = float(np.sum(long_contacts) / (2.0 * m))

        # Exposed proxy: residues with <= 8 CA neighbors within 10 A
        neighbors = np.sum(dist2 < 100.0, axis=1) - 1
        exposed = (neighbors <= 8).astype(np.float32)
        exposed_hydro_proxy = float(np.mean(exposed * h_sub))

        vec = [
            mean_plddt, std_plddt, idr_frac, high_conf_frac,
            norm_rg, long_range_density, exposed_hydro_proxy, 1.0
        ]
    except Exception:
        vec = default_vec

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(vec, f)
    return vec


def fetch_gtex_features(gene: str) -> list:
    """
    8-d GTEx AD brain-region expression features:
    [log1p(Hippocampus), log1p(Frontal_Cortex), log1p(Anterior_Cingulate),
     log1p(Amygdala), log1p(Cerebellum), hippo_vs_cerebellum_log2,
     brain_mean_log1p, gtex_available]
    """
    if not isinstance(gene, str) or not gene.strip():
        return [0.0] * 8
    g = gene.strip().upper()
    cache_file = os.path.join(GTEX_CACHE_DIR, f"{g}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    default_vec = [0.0] * 8
    try:
        # Step 1: resolve gene symbol to versioned gencodeId
        ref_url = (
            "https://gtexportal.org/api/v2/reference/gene?"
            + urllib.parse.urlencode({"geneId": g, "gencodeVersion": "v26", "genomeBuild": "GRCh38/hg38"})
        )
        req = urllib.request.Request(ref_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            ref_data = json.loads(resp.read().decode("utf-8")).get("data", [])
        if not ref_data:
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(default_vec, f)
            return default_vec

        gencode_id = ref_data[0]["gencodeId"]
        exp_url = (
            "https://gtexportal.org/api/v2/expression/medianGeneExpression?"
            + urllib.parse.urlencode({"gencodeId": gencode_id, "datasetId": "gtex_v8"})
        )
        req2 = urllib.request.Request(exp_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req2, timeout=10) as resp:
            exp_data = json.loads(resp.read().decode("utf-8")).get("data", [])

        tissue_map = {row["tissueSiteDetailId"]: float(row["median"]) for row in exp_data}
        vals = [math.log1p(max(0.0, tissue_map.get(t, 0.0))) for t in GTEX_TISSUES]
        hippo = tissue_map.get("Brain_Hippocampus", 0.0)
        cereb = tissue_map.get("Brain_Cerebellum", 0.0)
        hippo_vs_cereb = float(math.log2((hippo + 1.0) / (cereb + 1.0)))
        brain_mean = float(np.mean(vals))
        vec = vals + [hippo_vs_cereb, brain_mean, 1.0]
    except Exception:
        vec = default_vec

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(vec, f)
    return vec


def build_split_features(split_name: str, df_split: pd.DataFrame, df_meta: pd.DataFrame, string_map: dict, workers: int):
    df = df_split.merge(df_meta[["sample_id", "accession", "gene"]], on="sample_id", how="left")
    n = len(df)
    print(f"\n[Split: {split_name}] Processing {n} proteins...")
    prefetch_uniprot_batch(df["accession"].tolist())

    seq_feats = np.array([extract_sequence_motif_features(s) for s in df["sequence"]], dtype=np.float32)
    ext_bio_feats = np.array([extract_extended_biophysics(s) for s in df["sequence"]], dtype=np.float32)
    str_feats = np.array([extract_string_v4_vector(g, string_map) for g in df["gene"]], dtype=np.float32)

    af_feats = np.zeros((n, 8), dtype=np.float32)
    gtex_feats = np.zeros((n, 8), dtype=np.float32)
    subcell_feats = np.zeros((n, 10), dtype=np.float32)
    pathway_feats = np.zeros((n, 12), dtype=np.float32)
    domain_feats = np.zeros((n, 12), dtype=np.float32)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        af_futures = {pool.submit(fetch_alphafold_features, acc): i for i, acc in enumerate(df["accession"])}
        gtex_futures = {pool.submit(fetch_gtex_features, g): i for i, g in enumerate(df["gene"])}
        up_futures = {pool.submit(fetch_uniprot_biology_features, acc): i for i, acc in enumerate(df["accession"])}

        for fut in as_completed(af_futures):
            idx = af_futures[fut]
            af_feats[idx] = fut.result()

        for fut in as_completed(gtex_futures):
            idx = gtex_futures[fut]
            gtex_feats[idx] = fut.result()

        for fut in as_completed(up_futures):
            idx = up_futures[fut]
            sc_v, pw_v, dm_v = fut.result()
            subcell_feats[idx] = sc_v
            pathway_feats[idx] = pw_v
            domain_feats[idx] = dm_v

    elapsed = time.time() - t0
    af_cov = int(np.sum(af_feats[:, -1] > 0.5))
    gtex_cov = int(np.sum(gtex_feats[:, -1] > 0.5))
    print(f"  Done in {elapsed:.1f}s | AlphaFold coverage: {af_cov}/{n} | GTEx coverage: {gtex_cov}/{n}")

    out_path = os.path.join(OUT_DIR, f"{split_name}_v4_features.npz")
    np.savez_compressed(
        out_path,
        sample_id=df["sample_id"].values,
        label=df["label"].values,
        cluster_id=df["cluster_id"].values,
        seq_motif=seq_feats,
        ext_biophysics=ext_bio_feats,
        string_v4=str_feats,
        alphafold_3d=af_feats,
        gtex_brain=gtex_feats,
        subcellular=subcell_feats,
        pathways=pathway_feats,
        domains=domain_feats,
    )
    print(f"  Saved -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract AD-TRACE v4.0 Multi-Omics Features")
    parser.add_argument("--splits", nargs="+", default=["train", "validation"], help="Splits to process (train, validation, test)")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent HTTP workers for cached API fetches")
    args = parser.parse_args()

    df_meta = pd.read_csv(os.path.join(DATA_PROCESSED, "protein_properties.csv"))
    string_map = fetch_string_scores_cached()

    split_files = {
        "train": "train_model.csv",
        "validation": "validation_model.csv",
        "test": "test_model.csv",
    }

    for sp in args.splits:
        if sp not in split_files:
            raise ValueError(f"Unknown split: {sp}")
        df_sp = pd.read_csv(os.path.join(DATA_MODELING, split_files[sp]))
        build_split_features(sp, df_sp, df_meta, string_map, args.workers)

    schema = {
        "prott5_pca": 280,
        "prott5_raw": 1024,
        "seq_motif": 40,
        "ext_biophysics": 12,
        "string_v4": len(ALL_SEEDS) + 4,
        "alphafold_3d": 7,
        "gtex_brain": 7,
        "subcellular": 10,
        "pathways": 12,
        "domains": 12,
        "total_balanced_400d": 280 + 40 + 12 + (len(ALL_SEEDS) + 4) + 7 + 7 + 10 + 12 + 12,
        "ad_pathway_seeds": AD_PATHWAY_SEEDS,
        "gtex_tissues": GTEX_TISSUES,
    }
    with open(os.path.join(OUT_DIR, "feature_schema_v4.json"), "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    print("\nFeature schema saved ->", os.path.join(OUT_DIR, "feature_schema_v4.json"))


if __name__ == "__main__":
    main()
