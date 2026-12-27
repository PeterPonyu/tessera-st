#!/usr/bin/env python3
"""Refit one analysis of the controls audit into a new folder.

--check only verifies the inputs and the imports; it fits nothing and writes nothing.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ['portable', 'source/scripts', '../src', 'validation-external', 'validation-extension']]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('analysis', choices=['primary', 'transfer', 'her2st', 'enhanced', 'hardening', 'dev', 'breadth', 'prepare'])
    parser.add_argument('--output-root', type=Path, required=True, help='new folder outside the repository')
    parser.add_argument('--data-dir', type=Path, default=ROOT.parents[1] / 'data', help='derived inputs (Figshare)')
    parser.add_argument('--raw-dir', type=Path, help='HER2ST files, fetched with acquire.py')
    parser.add_argument('--lab-root', type=Path, help='raw sources in the lab_relative_path layout of upstream-inputs.json')
    parser.add_argument('--proxy', help='optional HTTP proxy for downloads')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--objects', nargs='+', help='primary: only these datasets')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    output = args.output_root.resolve()
    if output == ROOT.parent or ROOT.parent in output.parents:
        parser.error('--output-root must be outside the repository')
    if output.exists():
        parser.error('--output-root must not exist yet')
    if args.lab_root:
        os.environ['TESSERA_LAB_ROOT'] = str(args.lab_root.resolve())
    import common
    import run_experiments as rx
    import run_followup as fu
    import run_transfer as rt
    import run_her2st_validation as hv
    import run_enhanced_targets as enhanced
    import run_extension as extension
    import prepare_data as prepare
    from acquire import check, sha
    manifest = json.loads((ROOT / 'provenance/upstream-inputs.json').read_text())
    data = args.data_dir.resolve()
    objects = args.objects or common.OBJECTS
    if args.analysis in ['primary', 'transfer', 'dev']:
        for name in objects if args.analysis == 'primary' else common.OBJECTS[:5] if args.analysis == 'transfer' else common.OBJECTS:
            meta = common.read(data / name / 'input.json')
            if sha(data / name / 'input.npz') != meta['matrix_sha256']:
                raise ValueError('Derived input changed: ' + name)
    if args.analysis in ['her2st', 'enhanced', 'hardening']:
        if args.raw_dir is None:
            parser.error('this analysis requires --raw-dir, filled by acquire.py')
        for row in manifest['acquisition']['her2st']:
            check(args.raw_dir / row['filename'], row)
    if args.analysis in ['breadth', 'prepare']:
        if args.lab_root is None:
            parser.error('this analysis requires --lab-root')
        for row in manifest['breadth_raw_sources'] if args.analysis == 'breadth' else manifest['primary_raw_sources']:
            path = args.lab_root / row['lab_relative_path']
            if sha(path) != row['sha256']:
                raise ValueError('Raw source changed: ' + row['lab_relative_path'])
    if args.check:
        print(json.dumps({'status': 'passed', 'analysis': args.analysis}))
        return
    output.mkdir(parents=True)
    if args.proxy:
        os.environ['TESSERA_FETCH_PROXY'] = args.proxy
    common.DATA = rx.DATA = rt.DATA = fu.DATA = data
    common.RESULTS = rx.RESULTS = rt.RESULTS = output / 'results'
    if args.raw_dir:
        hv.RAW = args.raw_dir.resolve()
    hv.OUT = output / 'validation-external/results'
    enhanced.OUT = hv.OUT / 'enhanced'
    extension.OUT = output / 'validation-extension/results'
    sys.argv = [str(Path(__file__))]
    if args.analysis == 'primary':
        sys.argv += ['--device', args.device, '--objects', *objects]
        rx.main()
    elif args.analysis == 'transfer':
        sys.argv += ['--device', args.device]
        rt.main()
    elif args.analysis == 'her2st':
        hv.main()
    elif args.analysis == 'enhanced':
        enhanced.main()
    elif args.analysis == 'prepare':
        prepare.LAB = args.lab_root.resolve()
        prepare.DATA = output / 'data'
        prepare.main()
    else:
        sys.argv += [args.analysis]
        extension.main()


if __name__ == '__main__':
    main()
