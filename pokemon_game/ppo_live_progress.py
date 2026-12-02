"""Publish PPO heartbeat progress to TensorBoard before the first rollout ends."""
import argparse
import fcntl
import json
import time
from pathlib import Path

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def publish(writer, heartbeat, target, wall_time=None):
    steps = int(heartbeat['transitions'])
    elapsed = float(heartbeat['elapsed_wall_seconds'])
    if steps < 0 or target <= 0 or elapsed < 0:
        raise ValueError('Invalid heartbeat')
    values = [Summary.Value(tag='progress/transitions', simple_value=steps),
              Summary.Value(tag='progress/percent_of_budget', simple_value=100.0 * steps / target),
              Summary.Value(tag='progress/elapsed_wall_hours', simple_value=elapsed / 3600.0)]
    writer.add_event(Event(wall_time=time.time() if wall_time is None else wall_time,
                           step=steps, summary=Summary(value=values)))
    writer.flush()
    return steps


def latest_thermal(path):
    try:
        with path.open('rb') as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 16384))
            lines = stream.read().decode('utf-8').splitlines()
        for line in reversed(lines):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get('event') in ('paused', 'continued', 'sample', 'cooling', 'sensor_error'):
                return event
    except FileNotFoundError:
        pass
    return {}


def report_line(heartbeat, target, rollout_size, thermal):
    steps = int(heartbeat['transitions'])
    current = steps % rollout_size
    if steps and current == 0:
        current = rollout_size
    event = thermal.get('event', 'unknown')
    if event == 'paused':
        state = 'paused:' + str(thermal.get('reason', 'unknown'))
    elif event in ('cooling', 'sensor_error'):
        state = event
    elif event == 'sample':
        state = 'paused' if thermal.get('child_stopped') else str(thermal.get('status', 'unknown'))
    else:
        state = event
    temp = thermal.get('temperature')
    training_metrics = 'not yet available' if steps < rollout_size else 'see run.log after logger dump'
    return (f"{time.strftime('%Y-%m-%d %H:%M:%S')}  transitions={steps:,}/{target:,} "
            f"({100.0 * steps / target:.3f}%)  first/current_rollout={current:,}/{rollout_size:,} "
            f"thermal_state={state}  last_thermal_sample_c={temp if temp is not None else 'unknown'}  "
            f"ppo_train_metrics={training_metrics}")


def follow(bundle, interval=5):
    bundle = bundle.resolve()
    if interval <= 0:
        raise ValueError('Interval must be positive')
    protocol = json.loads((bundle / 'protocol.json').read_text())
    target = int(protocol['actual_transitions'])
    rollout_size = int(protocol['workers']) * int(protocol['n_steps'])
    output = bundle / 'run' / 'tensorboard' / 'live_progress'
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.observer.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError('A live progress observer is already running') from error
    writer = EventFileWriter(str(output))
    last = None
    last_report_time = 0.0
    try:
        while True:
            heartbeat_path = bundle / 'run' / 'heartbeat.json'
            try:
                heartbeat = json.loads(heartbeat_path.read_text())
                step = int(heartbeat['transitions'])
                changed = step != last
                if changed:
                    last = publish(writer, heartbeat, target, heartbeat_path.stat().st_mtime)
                if changed or time.monotonic() - last_report_time >= 30:
                    line = report_line(heartbeat, target, rollout_size, latest_thermal(bundle / 'run-thermal.jsonl'))
                    with (bundle / 'run' / 'live_progress.log').open('a') as log:
                        log.write(line + '\n')
                    print(line, flush=True)
                    last_report_time = time.monotonic()
            except FileNotFoundError:
                pass
            try:
                state = json.loads((bundle / 'status.json').read_text())['stage']
                if state in ('complete', 'run_failed', 'smoke_failed') or state.startswith('stopped'):
                    break
            except FileNotFoundError:
                pass
            time.sleep(interval)
    finally:
        writer.close()
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    follow(args.bundle, args.interval)


if __name__ == '__main__':
    main()
