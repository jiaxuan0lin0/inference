from __future__ import annotations

from collections.abc import Callable
from contextlib import redirect_stdout
import io

import torch
from rsl_rl.utils.logger import Logger
from .episode_metrics import (divert_target_metrics, episode_means, expand_tables, flush_target_metrics,
                              one_event_per_step, write_scalar_metrics)

LoggerConsole = Callable[..., None]

class TaskLogger(Logger):
    """The task's logger. In the training process ``log`` reads the live values of one PPO update (the episode
    accumulators' drains, the course's metrics, the action std) and hands them, as plain host values, to the writer
    process (core/rl/log_writer.py); there ``write_log`` formats and writes them (console, TensorBoard, per-target
    files). ``console``: the stage's report (default: rsl_rl's block with the episode means)."""

    console: LoggerConsole | None = None
    curriculum_metrics_provider = None
    purge_step: int | None = None
    """A resumed run's first iteration: the writer's TensorBoard file drops the old run's later steps."""
    _target_layout_written = False

    def process_env_step(self, rewards, dones, extras, intrinsic_rewards=None) -> None:
        if self.writer is None and self.gpu_world_size == 1:
            return
        if "episode" in extras:
            self.ep_extras.append(extras["episode"])
        elif "log" in extras:
            self.ep_extras.append(extras["log"])
        if intrinsic_rewards is not None:
            self.cur_ereward_sum += rewards
            self.cur_ireward_sum += intrinsic_rewards
            self.cur_reward_sum += rewards + intrinsic_rewards
        else:
            self.cur_reward_sum += rewards
        self.cur_episode_length += 1
        done = dones > 0
        # The reported episodes are the training lanes' (environments 0 .. training_lanes - 1); the smoothness lanes'
        # episodes restart their sums without entering the history. Without a host synchronization: the step keeps
        # its training lanes' done mask and every training lane's sums (a copy, before the finished ones restart);
        # _flush_episode_history selects the finished rows once per update, in the same order.
        training = getattr(self, "training_lanes", None)
        lanes = slice(None) if training is None else slice(0, training)
        history = [self.cur_reward_sum[lanes], self.cur_episode_length[lanes]]
        if intrinsic_rewards is not None:
            history.extend((self.cur_ereward_sum[lanes], self.cur_ireward_sum[lanes]))
        if not hasattr(self, "_pending_episode_history"):
            self._pending_episode_history = []
        self._pending_episode_history.append((done[lanes], torch.stack(history, dim=1)))
        self.cur_reward_sum.masked_fill_(done, 0)
        self.cur_episode_length.masked_fill_(done, 0)
        if intrinsic_rewards is not None:
            self.cur_ereward_sum.masked_fill_(done, 0)
            self.cur_ireward_sum.masked_fill_(done, 0)

    def _flush_episode_history(self):
        pending = getattr(self, "_pending_episode_history", [])
        if pending:
            finished = torch.cat([mask for mask, _ in pending])
            rows = torch.cat([rows for _, rows in pending])[finished][-self.rewbuffer.maxlen:].cpu().tolist()
            buffers = [self.rewbuffer, self.lenbuffer]
            if self.cfg["algorithm"]["rnd_cfg"]:
                buffers.extend((self.erewbuffer, self.irewbuffer))
            for column, buffer in enumerate(buffers):
                buffer.extend(row[column] for row in rows)
            pending.clear()

    def init_logging_writer(self) -> None:
        """The code state (upstream) and, on the rank that writes, the writer process."""
        if self.log_dir is None or self.disable_logs:
            self.writer = None
            return
        self.logger_type = self.cfg.get("logger", "tensorboard").lower()
        if self.logger_type != "tensorboard":
            raise ValueError(f"TaskLogger writes TensorBoard files only; got logger={self.logger_type!r}")
        self._store_code_state()
        from .log_writer import LogWriter

        self.writer = LogWriter(self.writer_state())

    def stop_logging_writer(self) -> None:
        """Wait until the writer has written every queued report, then stop it."""
        if self.writer is not None:
            self.writer.close()

    def writer_state(self) -> dict:
        """The writer process's logger: the run's configuration, the targets, the stage's console and every plain value
        set on this logger (log_dir, num_envs, gpu_world_size, logger_type, purge_step, a stage's console constants)."""
        plain = (bool, int, float, str, type(None))
        state = {name: value for name, value in vars(self).items() if isinstance(value, plain)}
        state.update({name: getattr(self, name) for name in ("cfg", "target_ids", "console") if hasattr(self, name)})
        return state

    @staticmethod
    def writer_process_logger(state: dict, writer=None, staging_dir=None) -> "TaskLogger":
        """The writer process's logger, made from ``writer_state``; ``writer``: the TensorBoard writer (default: a new
        SummaryWriter in ``staging_dir``, else the run's directory); ``staging_dir``: where it writes its files (the
        TensorBoard events and target_metrics/, LogWriter's node-local copy of the run directory; default the run's
        directory)."""
        logger = TaskLogger.__new__(TaskLogger)
        logger.__dict__.update(state)
        if staging_dir is not None:
            logger.staging_dir = staging_dir
        if writer is None:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=staging_dir or logger.log_dir, flush_secs=10, purge_step=logger.purge_step)
        logger.writer = writer
        return logger

    def log(self, it, start_it, total_it, collect_time, learn_time, loss_dict, learning_rate, action_std, rnd_weight,
            print_minimal=False, width=80, pad=40) -> None:
        """The training process's part of one report: the live reads, then the writer's queue."""
        if self.writer is None:
            self.ep_extras.clear()
            getattr(self, "_pending_episode_history", []).clear()
            accumulator = getattr(self, "target_metric_accumulator", None)
            if accumulator is not None:
                accumulator.clear()
            for extra in getattr(self, "episode_total_accumulators", ()):
                extra.clear()
            return
        self._flush_episode_history()
        self.submit_report(episode_means(self), it=it, start_it=start_it, total_it=total_it, collect_time=collect_time,
                           learn_time=learn_time, loss_dict=loss_dict, learning_rate=learning_rate,
                           action_std=action_std, rnd_weight=rnd_weight, print_minimal=print_minimal, width=width,
                           pad=pad)

    def submit_report(self, means, it, start_it, total_it, collect_time, learn_time, loss_dict, learning_rate,
                      action_std, rnd_weight, print_minimal=False, width=80, pad=40) -> None:
        """One report to the writer: ``means`` (the episode means - scalars and per-target MetricTables - of this
        process, or the ranks' pooled ones, DistributedLogger) with the course's metrics, the reward history and the
        report's arguments as plain host values; a full queue drops it (LogWriter.submit)."""
        provider = self.curriculum_metrics_provider
        curriculum = None if provider is None else provider()
        self.ep_extras = []
        buffers = ["rewbuffer", "lenbuffer"] + (["erewbuffer", "irewbuffer"] if self.cfg["algorithm"]["rnd_cfg"] else [])
        self.writer.submit({
            "means": means, "curriculum": curriculum,
            "buffers": {name: list(getattr(self, name)) for name in buffers},
            "kwargs": {"it": it, "start_it": start_it, "total_it": total_it, "collect_time": collect_time,
                       "learn_time": learn_time, "learning_rate": learning_rate,
                       # Plain host values: a tensor crossing the queue would move its storage into shared memory
                       # behind multiprocessing's file-descriptor server thread.
                       "loss_dict": {key: value.item() if isinstance(value, torch.Tensor) else value
                                     for key, value in loss_dict.items()},
                       # The mean the report prints, taken on the policy's device.
                       "action_std": action_std.detach().mean().item(), "rnd_weight": rnd_weight,
                       "print_minimal": print_minimal, "width": width, "pad": pad},
        })

    def write_log(self, payload: dict) -> None:
        """The writer process's part of one report: the logger holds the training process's values (its episode means
        as one pooled entry - every MetricTable expanded into its scalars, the tags and values one process logged
        before - the course's metrics, the reward history), then the report as it ran synchronously; then the writer's
        count of the reports it dropped (``Perf/log_writer_dropped_updates``, LogWriter)."""
        self.ep_extras = [expand_tables(payload["means"])]
        curriculum = payload["curriculum"]
        self.curriculum_metrics_provider = None if curriculum is None else (lambda: curriculum)
        for name, values in payload["buffers"].items():
            setattr(self, name, values)
        # The report reads the action std as rsl_rl passes it: a tensor (its float32 mean, exact).
        kwargs = {**payload["kwargs"], "action_std": torch.tensor(payload["kwargs"]["action_std"])}
        try:
            self._log(**kwargs)
        finally:
            # A run with more than PER_TARGET_TENSORBOARD_LIMIT targets: this call's per-target scalars, one file.
            flush_target_metrics(self, kwargs["it"])
        self.writer.add_scalar("Perf/log_writer_dropped_updates", payload["dropped_updates"], kwargs["it"])

    def save_model(self, path: str, it: int) -> None:
        """A checkpoint (the stage runner's save point or save, on the rank that writes): the writer copies its files
        into the run directory once the reports queued before are written (LogWriter.request_flush)."""
        super().save_model(path, it)
        if self.writer is not None:
            self.writer.request_flush()

    def _log(self, it, start_it, total_it, collect_time, learn_time, loss_dict, learning_rate, action_std, rnd_weight,
             print_minimal=False, width=80, pad=40) -> None:
        kwargs = {"it": it, "start_it": start_it, "total_it": total_it, "collect_time": collect_time,
                  "learn_time": learn_time, "loss_dict": loss_dict, "learning_rate": learning_rate,
                  "action_std": action_std, "rnd_weight": rnd_weight, "print_minimal": print_minimal,
                  "width": width, "pad": pad}
        if self.console is None:
            metrics = write_scalar_metrics(self, episode_means(self), it)
            kwargs["loss_dict"] = divert_target_metrics(self, loss_dict, loss=True)
            self.ep_extras = []
            if print_minimal or not metrics:
                with one_event_per_step(self):
                    return super().log(**kwargs)
            # Preserve the standard console block without sending each host
            # scalar back through CUDA in the upstream logger.
            captured = io.StringIO()
            try:
                with redirect_stdout(captured), one_event_per_step(self):
                    super().log(**kwargs)
            except Exception:
                print(captured.getvalue(), end="")
                raise
            extras = "".join(f"{(key if '/' in key else 'Mean episode ' + key) + ':':>{pad}} {value:.4f}\n"
                             for key, value in metrics.items())
            separator = "-" * width + "\n"
            print(captured.getvalue().replace(separator, extras + separator, 1), end="")
            return
        return self.console(self, **kwargs)

__all__ = ["LoggerConsole", "TaskLogger"]
