# Migration report
- From: /home/zwang266/ODC_A100_Profiling
- To:   /mnt/data/zwang266/ODC_A100_Profiling
- Finished: 2026-12-16 16:28:08
- Experiment status at migration: COMPLETED
- Files verified by SHA-256: 287 (manifests: .migration_manifest_src.sha256 / _dest.sha256)
- rsync -aHAX copy; rsync -c dry-run shows no content/permission/timestamp differences; hidden files included (1 hidden entries)
- Code paths fixed: none needed (scripts locate the project from their own path)
- Historical logs/JSON keep the original /home path as provenance (not modified).
- Runnability: bash -n, py_compile, imports, CPU tiny training step, NVML read, check_environment,
  analyze + plot regenerated into _migration_verify/ and CSVs byte-identical to migrated results.
- conda env 'neo' was NOT moved or modified (still /home/zwang266/miniconda3/envs/neo/bin/python).
- OLD DIRECTORY NOT DELETED. After user confirmation:  rm -rf /home/zwang266/ODC_A100_Profiling
