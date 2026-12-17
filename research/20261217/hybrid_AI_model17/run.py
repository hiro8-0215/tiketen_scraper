"""Model17 CLI. Training and LLM extraction require explicit stages."""
import argparse
import json
from provenance import json_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audit', 'preflight', 'prepare', 'backtest', 'update', 'evaluate', 'results'])
    parser.add_argument('--reference', default='legacy', help='legacy, current, or Model16 artifact directory')
    parser.add_argument('--cutoff', help='Cannot precede reference training cutoff')
    parser.add_argument('--end', help='Evaluation end; defaults to latest observation')
    parser.add_argument('--refine', action='store_true', help='Also test one stronger-regularization candidate; same rows/iterations')
    parser.add_argument('--retry-failed', action='store_true', help='prepare only: regenerate unavailable semantic entries too')
    args = parser.parse_args()
    import workflow
    if args.retry_failed and args.stage != 'prepare':
        parser.error('--retry-failed is only valid for prepare')
    if args.stage == 'prepare':
        result = workflow.prepare(args.retry_failed)
    elif args.stage in ('audit', 'results'):
        result = getattr(workflow, args.stage)()
    elif args.stage in ('backtest', 'update'):
        result = workflow.train_stage(args)
    else:
        result = getattr(workflow, args.stage)(args)
    if result is not None:
        print(json.dumps(json_value(result), ensure_ascii=False, indent=2))
    if args.stage == 'preflight' and result['blocking_errors']:
        raise SystemExit('Preflight is not ready. See artifacts_v2/preflight.json; no training executed.')


if __name__ == '__main__':
    main()
