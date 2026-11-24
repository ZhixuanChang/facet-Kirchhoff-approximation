"""Explicit, resumable commands for the frozen rigid RF campaign."""
import argparse
import json
from pathlib import Path

from .campaign import Campaign, freeze_run
from .supervisor import _lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze')
    freeze.add_argument('--output', required=True)
    for name in ('preflight', 'run', 'report', 'status', 'audit', 'import-comsol'):
        command = commands.add_parser(name)
        command.add_argument('--run', required=True)
        if name in ('preflight', 'run'):
            command.add_argument('--resume', action='store_true')
            command.add_argument('--max-jobs', type=int)
        if name == 'report':
            command.add_argument('--output')
        if name == 'import-comsol':
            command.add_argument('--receipt', required=True)
    args = parser.parse_args()
    if args.command == 'freeze':
        print(freeze_run(args.output))
        return
    campaign = Campaign(args.run)
    if args.command in ('preflight', 'run'):
        from .schedule import preflight_tasks, main_tasks, run_tasks
        with _lock(campaign.root/'controller.lock'):
            campaign.assert_frozen()
            tasks = preflight_tasks() if args.command == 'preflight' else main_tasks(campaign)
            run_tasks(campaign, tasks, max_jobs=args.max_jobs)
    elif args.command == 'status':
        print(json.dumps(dict(cases=campaign.case_table(), qualification=campaign.state()['qualification'],
                              budget=json.loads((campaign.root/'budget.json').read_text())), indent=2))
    elif args.command == 'report':
        from .report import generate_report
        print(generate_report(campaign.root, args.output))
    elif args.command == 'audit':
        from .report import audit_run
        print(json.dumps(audit_run(campaign.root), indent=2))
    elif args.command == 'import-comsol':
        result = campaign.import_comsol(args.receipt)
        print(json.dumps(dict(status=result.status, case_sha256=result.case_sha256)))


if __name__ == '__main__':
    main()
