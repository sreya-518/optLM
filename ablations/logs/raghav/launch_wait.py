"""Run the original ablation CLI one trial at a time, waiting for released ports."""
import subprocess
import sys

from ablations import run
from contbatching.benchmark import wait_for_free_port


def main():
    for config, workload, rate, repeat in run.jobs(
            list(run.ASSIGNMENTS['raghav']), ['chat', 'agent'], list(run.RATES), [0, 1, 2]):
        wait_for_free_port(8012)
        wait_for_free_port(8013)
        subprocess.run([sys.executable, '-m', 'ablations.run', '--configs', config,
                        '--workloads', workload, '--rates', str(rate), '--repeats', str(repeat)], check=True)


if __name__ == '__main__':
    main()
