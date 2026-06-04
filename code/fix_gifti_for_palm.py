"""
修复 GIFTI 文件格式以兼容 PALM
==========================================
问题: PALM 读取 wb_command 默认输出的 GZIP_BASE64_BINARY 格式 GIFTI 时
      会触发 "无法识别的字段名称 data" 错误

解决: 用 wb_command -gifti-convert 把所有 .func.gii 文件转成 BASE64_BINARY

用法:
  python fix_gifti_for_palm.py
"""

import subprocess
from pathlib import Path

# 定位所有需要修复的 GIFTI 文件
WORKDIR = Path("/mnt/e/Challenge_Dopa/Stage3_workdir")

# 收集所有 merged_*.func.gii 文件
print("="*70)
print("修复 GIFTI 文件格式以兼容 PALM")
print("="*70)

target_files = []

# group_stats（step2 用）
for qc in ['lenient', 'strict']:
    group_dir = WORKDIR / f"group_stats_{qc}"
    if group_dir.exists():
        for f in group_dir.rglob("merged_*.func.gii"):
            target_files.append(f)

# symptom_correlation（step4 用）
for qc in ['lenient', 'strict']:
    sym_dir = WORKDIR / f"symptom_correlation_{qc}"
    if sym_dir.exists():
        for f in sym_dir.rglob("merged_*.func.gii"):
            target_files.append(f)

# 也修复 _split_cache 里的（虽然 merged 后这些不再用，但以防万一）
# 实际上 split_cache 里的不需要修复，因为它们只是中间文件

print(f"\n找到 {len(target_files)} 个 GIFTI 文件需要转换")

if not target_files:
    print("⚠️ 没找到 merged_*.func.gii 文件")
    print("   请确认你已经跑过 step2_palm.py 准备脚本")
    exit(1)

print("\n开始转换（每个文件约 1-3 秒）...\n")

success = 0
failed = 0

for i, f in enumerate(target_files, 1):
    rel_path = f.relative_to(WORKDIR)
    print(f"[{i}/{len(target_files)}] {rel_path.parent.name}/{f.name}", end=" ... ")
    
    # 备份原文件（防止意外）
    # 实际上 wb_command -gifti-convert 是原地覆盖，不需要备份
    
    cmd = ['wb_command', '-gifti-convert', 'BASE64_BINARY', str(f), str(f)]
    try:
        result = subprocess.run(' '.join(cmd), shell=True, check=True,
                               capture_output=True, text=True)
        print("✓")
        success += 1
    except subprocess.CalledProcessError as e:
        print(f"✗ {e.stderr[:100]}")
        failed += 1

print(f"\n{'='*70}")
print(f"完成: {success} 成功, {failed} 失败")
print(f"{'='*70}")

if failed == 0:
    print("\n✅ 全部修复完成，现在可以重新跑 PALM 了")
else:
    print(f"\n⚠️ 有 {failed} 个文件转换失败，请检查输出")
