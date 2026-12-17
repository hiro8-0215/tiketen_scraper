"""Model18 CLI. Training and LLM extraction require explicit stages."""
import argparse
import json
import threading
import time
from runtime_env import check_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check-env', 'preflight', 'prepare', 'backtest', 'update', 'evaluate', 'results'])
    parser.add_argument('--reference', default='current', help='current or explicit Model16 artifact directory')
    parser.add_argument('--cutoff', help='Training cutoff: YYYY-MM-DD (inclusive day) or exact local timestamp')
    parser.add_argument('--end', help='Evaluation end: YYYY-MM-DD (inclusive day) or exact local timestamp; defaults to latest observation')
    parser.add_argument('--refine', action='store_true', help='Also test one stronger-regularization candidate; same rows/iterations')
    parser.add_argument('--retry-failed', action='store_true', help='prepare only: regenerate unavailable semantic entries too')
    parser.add_argument('--check-gpu', action='store_true', help='check-env only: also check Qwen dependencies and CUDA')
    args = parser.parse_args()
    if args.stage in ('preflight', 'backtest') and not args.cutoff:
        parser.error('--cutoff is required: fix the development training deadline explicitly')
    if args.retry_failed and args.stage != 'prepare':
        parser.error('--retry-failed is only valid for prepare')
    if args.stage == 'prepare' and args.end is not None and args.cutoff is None:
        parser.error('prepare --end requires --cutoff')
    if args.check_gpu and args.stage != 'check-env':
        parser.error('--check-gpu is only valid for check-env')
    if args.stage == 'check-env':
        print(json.dumps(check_runtime(gpu=args.check_gpu, import_cpu=True), ensure_ascii=False, indent=2))
        return
    check_runtime(gpu=args.stage == 'prepare')
    import workflow
    from provenance import json_value
    started = time.monotonic()
    finished = threading.Event()
    def heartbeat():
        while not finished.wait(30):
            print(f'[Model18] {args.stage}: process alive; elapsed {(time.monotonic()-started)/60:.1f} min. This is a liveness signal, not a completion percentage.', flush=True)
    threading.Thread(target=heartbeat, daemon=True).start()
    if args.stage == 'prepare':
        result = workflow.prepare(args)
    elif args.stage in ('audit', 'results'):
        result = getattr(workflow, args.stage)()
    elif args.stage in ('backtest', 'update'):
        try:
            result = workflow.train_stage(args)
        except workflow.SemanticPreparationRequired as exc:
            print(exc, flush=True)
            raise SystemExit(2) from None
    else:
        result = getattr(workflow, args.stage)(args)
    if result is not None:
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2))
    if args.stage == 'preflight' and result['blocking_errors']:
        print('\n[Model18] 事前確認で学習を停止しました:', flush=True)
        for error in result['blocking_errors']:
            print(f'  - {error}', flush=True)
        raise SystemExit('学習未実行。上の停止理由を確認してください。詳細: artifacts_v2/preflight.json')


if __name__ == '__main__':
    main()
