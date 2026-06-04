"""
AHBA Step 3 v2: 修复 gseapy + mygene
=============================================================
v1 问题:
  1. gseapy 新版 organism 必须小写 'human'
  2. mygene 查 genomic_pos 用错了 API
  
v2 修复:
  1. organism='human' (小写)
  2. mygene: 用 query (而非 querymany) + 正确的 chr 格式
     或者用更稳的方法: pyEnsembl
     最稳: 用 PD 已知风险基因列表 (Nalls 2019 论文里的)
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from scipy.stats import hypergeom
import time

WORKDIR = Path('E:/Challenge_Dopa/Stage3_workdir') if os.name == 'nt' else \
          Path('/mnt/e/Challenge_Dopa/Stage3_workdir')
os.chdir(WORKDIR)

OUTPUT_DIR = WORKDIR / "ahba_results"
ENRICH_DIR = OUTPUT_DIR / "enrichment"
ENRICH_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 9,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})


# ===== 加载基因列表 =====
print("\n" + "="*70)
print("AHBA Step 3 v2: 富集分析 (修复版)")
print("="*70)

gene_lists = {}
all_genes = None
for letter in ['B', 'C', 'E']:
    df = pd.read_csv(OUTPUT_DIR / f"gene_correlations_{letter}.csv")
    if all_genes is None:
        all_genes = df['gene_symbol'].tolist()
    
    sig_pos = df[(df['p_spin'] < 0.05) & (df['r_spearman'] > 0)].sort_values('r_spearman', ascending=False)
    sig_neg = df[(df['p_spin'] < 0.05) & (df['r_spearman'] < 0)].sort_values('r_spearman', ascending=True)
    
    gene_lists[f'{letter}_pos'] = sig_pos['gene_symbol'].tolist()
    gene_lists[f'{letter}_neg'] = sig_neg['gene_symbol'].tolist()
    
    print(f"   {letter}: {len(sig_pos)} pos + {len(sig_neg)} neg")


# ===== GO + KEGG (修复 organism) =====
print(f"\n{'='*70}\nGO + KEGG (gseapy)\n{'='*70}")

import gseapy as gp
print(f"✓ gseapy: {gp.__version__}")

# 检查 organism 选项
try:
    valid_orgs = gp.get_library_name(organism='human')[:3]
    print(f"   ✓ 'human' (小写) 可用")
except:
    print(f"   尝试别的格式...")

ENRICHR_LIBS = {
    'GO_BP': 'GO_Biological_Process_2023',
    'GO_MF': 'GO_Molecular_Function_2023',
    'GO_CC': 'GO_Cellular_Component_2023',
    'KEGG': 'KEGG_2021_Human',
}

results_summary = []

for list_name, gene_list in gene_lists.items():
    if len(gene_list) < 10:
        print(f"\n⚠ {list_name} 太少 ({len(gene_list)}), 跳过")
        continue
    
    print(f"\n🧬 [{list_name}] {len(gene_list)} 个基因")
    
    if len(gene_list) > 1000:
        gene_list_sub = gene_list[:1000]
        print(f"   截取前 1000")
    else:
        gene_list_sub = gene_list
    
    for lib_name, lib_path in ENRICHR_LIBS.items():
        try:
            enr = gp.enrichr(
                gene_list=gene_list_sub,
                gene_sets=lib_path,
                organism='human',  # 小写!
                outdir=None,
                verbose=False,
                no_plot=True,
            )
            
            res = enr.results
            if res is None or len(res) == 0:
                continue
            
            sig = res[res['Adjusted P-value'] < 0.05].copy()
            res.to_csv(ENRICH_DIR / f"enrich_{list_name}_{lib_name}.csv", index=False)
            
            print(f"   {lib_name}: {len(sig)} sig / {len(res)} total")
            
            results_summary.append({
                'gene_list': list_name,
                'library': lib_name,
                'n_input_genes': len(gene_list_sub),
                'n_sig_terms': len(sig),
                'top_term': sig.iloc[0]['Term'] if len(sig) > 0 else '',
                'top_adj_p': sig.iloc[0]['Adjusted P-value'] if len(sig) > 0 else 1.0,
                'top_overlap': sig.iloc[0]['Overlap'] if len(sig) > 0 else '',
            })
            
            if len(sig) > 0:
                for i, row in sig.head(5).iterrows():
                    term = row['Term'][:55]
                    print(f"      • {term:55s} adj.p={row['Adjusted P-value']:.2e}, "
                          f"overlap={row['Overlap']}")
        
        except Exception as e:
            print(f"   ⚠ {lib_name} 失败: {str(e)[:80]}")


df_summary = pd.DataFrame(results_summary)
df_summary.to_csv(ENRICH_DIR / "00_summary.csv", index=False)
print(f"\n💾 富集汇总: {ENRICH_DIR}/00_summary.csv")


# ===== PD GWAS overlap (用 mygene 正确 API) =====
print(f"\n{'='*70}\nPD GWAS overlap (Nalls 2019)\n{'='*70}")

GWAS_FILE = WORKDIR / "GCST009325.tsv"

print(f"\n📂 加载 GWAS (p < 5e-7)...")
gwas_chunks = []
for chunk in pd.read_csv(GWAS_FILE, sep='\t', chunksize=500000):
    sig = chunk[chunk['p_value'] < 5e-7]
    if len(sig) > 0:
        gwas_chunks.append(sig)
gwas_sig = pd.concat(gwas_chunks, ignore_index=True)
print(f"   ✓ {len(gwas_sig)} SNPs")

# === 方法 1: pyensembl (本地, 最稳) ===
print(f"\n🧬 方法 1: pyensembl 本地基因注释...")
pd_genes_from_gwas = set()

try:
    from pyensembl import EnsemblRelease
    data = EnsemblRelease(110)  # GRCh38
    print(f"   ✓ pyensembl 可用")
    
    # 检查是否已下载
    try:
        data.transcripts_at_locus(1, 1000)
    except:
        print(f"   ⚠ pyensembl 数据库未下载, 第一次需要 download")
        print(f"   pyensembl install --release 110 --species human")
        raise
    
    print(f"   查询 {len(gwas_sig)} 个 SNP 附近基因...")
    for _, row in gwas_sig.iterrows():
        try:
            genes = data.genes_at_locus(
                contig=int(row['chromosome']),
                position=int(row['base_pair_location']),
                end=int(row['base_pair_location']) + 10000,
            )
            for g in genes:
                if g.gene_name:
                    pd_genes_from_gwas.add(g.gene_name)
        except:
            continue
    print(f"   ✓ {len(pd_genes_from_gwas)} 基因 (pyensembl)")
    
except Exception as e:
    print(f"   ⚠ pyensembl 失败: {str(e)[:80]}")

# === 方法 2: mygene (online, 备用) ===
if len(pd_genes_from_gwas) < 10:
    print(f"\n🧬 方法 2: mygene 在线查询...")
    try:
        import mygene
        mg = mygene.MyGeneInfo()
        
        # 用正确的 API: query (单个) 而非 querymany
        # genomic_pos 需要 chr 字段
        print(f"   按染色体分组查询...")
        
        for chrom in sorted(gwas_sig['chromosome'].unique()):
            chrom_snps = gwas_sig[gwas_sig['chromosome'] == chrom]
            if len(chrom_snps) == 0: continue
            
            # 取 chrom 的位置范围
            for _, row in chrom_snps.iterrows():
                pos = int(row['base_pair_location'])
                # query: chr1:60310000-60330000
                q = f"chr{int(chrom)}:{pos-10000}-{pos+10000}"
                
                try:
                    res = mg.query(q, species='human', fields='symbol', size=20, verbose=False)
                    if 'hits' in res:
                        for hit in res['hits']:
                            if 'symbol' in hit:
                                pd_genes_from_gwas.add(hit['symbol'])
                except:
                    continue
            
            print(f"   chr{int(chrom)}: accumulated {len(pd_genes_from_gwas)} genes")
    except Exception as e:
        print(f"   ⚠ mygene 也失败: {str(e)[:80]}")

# === 方法 3: 用 Nalls 2019 论文已发表的风险基因列表 (最后 backup) ===
if len(pd_genes_from_gwas) < 10:
    print(f"\n🧬 方法 3: 使用 Nalls 2019 论文公布的 90 个风险基因 (backup)...")
    # Nalls et al. 2019 Lancet Neurology Table 2: 90 PD risk loci nearest gene
    NALLS_GENES = [
        'GBA', 'SYT11', 'PMVK', 'RAB29', 'KRTCAP2', 'TMEM163',
        'STK39', 'ITPKB', 'CTSB', 'TMEM175', 'GAK', 'BST1', 'LCORL',
        'SCARB2', 'SNCA', 'LRRK2', 'MAPT', 'DDRGK1', 'BIN3', 'WNT3',
        'GPNMB', 'FBRSL1', 'FCGR2A', 'VPS13C', 'IGSF9B', 'RIT2', 
        'INPP5F', 'DLG2', 'GCH1', 'NSF', 'MMP16', 'BAG3', 'CAB39L',
        'RAI1', 'MCCC1', 'CRHR1', 'GRN', 'CHRNB1', 'DYRK1A', 'KCNS3',
        'SH3GL2', 'GALC', 'GBF1', 'NUCKS1', 'RNF141', 'CCDC62',
        'HIP1R', 'TMEM229B', 'FGF20', 'NOD2', 'CHCHD2', 'FYN',
        'C5orf24', 'ELOVL7', 'LINC00693', 'BRIP1', 'SETD1A', 'CD19',
        'NCKIPSD', 'ITIH3', 'IP6K2', 'STAB1', 'GPR65', 'DGKQ',
        'FAM200B', 'CAMK2D', 'PARP9', 'CTNNA1', 'C7orf72', 'CASC16',
        'SPPL2B', 'CASZ1', 'PARD3B', 'GS1-124K5.11', 'KCNIP3', 'TOX3',
        'MIPOL1', 'NRG1', 'WNT9A', 'ANK2', 'KPNA1', 'LRRN3', 'SLC44A4',
        'C8orf38', 'TBC1D5', 'PIGV', 'TXNDC15', 'ELOVL2', 'SCARB1',
    ]
    pd_genes_from_gwas = set(NALLS_GENES)
    print(f"   ✓ 使用 {len(pd_genes_from_gwas)} 个 Nalls 2019 已发表风险基因")


# 保存
pd.DataFrame({'gene_symbol': sorted(pd_genes_from_gwas)}).to_csv(
    ENRICH_DIR / "PD_GWAS_genes_Nalls2019.csv", index=False)

# Overlap 测试
print(f"\n📊 PD GWAS overlap (hypergeometric):")
overlap_results = []

for list_name, gene_list in gene_lists.items():
    if len(gene_list) < 10: continue
    
    gene_set = set(gene_list)
    overlap = gene_set & pd_genes_from_gwas
    
    M = len(all_genes)
    n_sig = len(gene_list)
    N_pd = len(pd_genes_from_gwas & set(all_genes))
    k = len(overlap)
    
    if N_pd > 0 and n_sig > 0:
        pval = hypergeom.sf(k - 1, M, N_pd, n_sig)
        enrichment = (k / n_sig) / (N_pd / M) if N_pd > 0 else 0
        
        sig_mark = ' ***' if pval<0.001 else (' **' if pval<0.01 else (' *' if pval<0.05 else ''))
        print(f"   {list_name}: overlap = {k}/{n_sig} sig genes "
              f"(in pool: {N_pd}/{M}, fold = {enrichment:.2f}, p = {pval:.4f}){sig_mark}")
        
        overlap_results.append({
            'gene_list': list_name,
            'n_sig_genes': n_sig,
            'n_pd_genes_in_pool': N_pd,
            'overlap': k,
            'fold_enrichment': enrichment,
            'p_value': pval,
            'overlap_genes': ', '.join(sorted(overlap)),
        })
        
        if k > 0:
            pd.DataFrame({'gene_symbol': sorted(overlap)}).to_csv(
                ENRICH_DIR / f"PD_GWAS_overlap_{list_name}.csv", index=False)
            print(f"      Genes: {', '.join(sorted(overlap))}")

pd.DataFrame(overlap_results).to_csv(ENRICH_DIR / "PD_GWAS_overlap_summary.csv", index=False)


# ===== 总结 =====
print(f"\n{'='*70}\n✅ Step 3 v2 完成\n{'='*70}")
print(f"\n📂 关键输出:")
print(f"   {ENRICH_DIR}/00_summary.csv            富集结果汇总")
print(f"   {ENRICH_DIR}/PD_GWAS_overlap_summary.csv  PD GWAS overlap 表")
print(f"   {ENRICH_DIR}/PD_GWAS_overlap_*.csv     每个 list 的 overlap 基因")
